//! WMV2 decoder.
//!
//! Port of FFmpeg release/9.1 `libavcodec/wmv2dec.c` (in 9.1 the former
//! wmv2.c contents - MSPEL quarter-pel luma MC, per-block ABT add, the
//! 4x4/8x4 IDCTs - are part of wmv2dec.c, and the ABT scan tables are in
//! `libavcodec/wmv2data.c`). The shared MS-MPEG4 machinery (VLC/RL tables,
//! block decode, DC/AC prediction, MV prediction, slices) lives in
//! `crate::msmpeg4`.
//!
//! Supported: WMV2 (AV_CODEC_ID_WMV2), yuv420p, I/P pictures, the 4-byte
//! WMV2 extradata header, per-macroblock skip maps, per-MB/per-block RL
//! table selection, MSPEL quarter-pel luma motion, ABT 8x4/4x8 blocks and
//! the H.263 loop filter.
//!
//! Oracle coverage (tests/oracle_wmv.rs): standard WMV2 streams from the
//! system FFmpeg 9.1 encoder are pixel-exact, including streams with the
//! loop filter enabled (`-flags +loop`) and odd frame sizes. The FFmpeg
//! encoder never emits MSPEL/ABT/IntraX8, so:
//! - MSPEL was additionally verified pixel-exact against the C decoder on
//!   a stream whose per-frame `mspel` bit was patched to 1.
//! - ABT 8x4/4x8 is implemented; its two IDCTs were verified against the C
//!   `ff_simple_idct84_add`/`ff_simple_idct48_add` on 600 random blocks,
//!   but no full ABT stream could be oracle-verified (corrupted streams
//!   diverge due to the unported error concealment).
//!
//! Deliberately unsupported: IntraX8 (`j_type == 1` intra-4x4 MBs,
//! intrax8.c) is declined with AVERROR_PATCHWELCOME; the FFmpeg WMV2
//! encoder never emits it (j_type is always 0).

use crate::msmpeg4::{
    avg2, clip_i32, decode012, emulated_edge_mc, mid_pred, pix_op8, tables, Gd, MsCore, MsVersion,
    Pic, PixOp, AVERROR_PATCHWELCOME, AV_PICTURE_TYPE_I, AV_PICTURE_TYPE_P, FRAME_SKIPPED,
    MB_TYPE_16X16, MB_TYPE_FORWARD_MV, MB_TYPE_SKIP, MV_DIR_FORWARD, MV_TYPE_16X16,
};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_WMV2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{pixfmt::*, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const SKIP_TYPE_NONE: i32 = 0;
const SKIP_TYPE_MPEG: i32 = 1;
const SKIP_TYPE_ROW: i32 = 2;
const SKIP_TYPE_COL: i32 = 3;

/// `wmv2_get_cbp_table_index`.
fn cbp_table_index(qscale: i32, cbp_index: i32) -> i32 {
    const MAP: [[i32; 3]; 3] = [[0, 2, 1], [1, 0, 2], [2, 1, 0]];
    let r = usize::from(qscale > 10) + usize::from(qscale > 20);
    MAP[r][cbp_index.clamp(0, 2) as usize]
}

// ============================================================================
// MSPEL (quarter-pel luma) interpolation - wmv2dec.c
// ============================================================================

#[inline]
fn crop(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn mspel8_h_lowpass(src: &[u8], so: usize, ss: usize, dst: &mut [u8], ds: usize, h: usize) {
    let at = |base: usize, k: i32| -> i32 {
        let idx = base as i64 + k as i64;
        if idx >= 0 && (idx as usize) < src.len() {
            src[idx as usize] as i32
        } else {
            0
        }
    };
    for i in 0..h {
        let s = so + i * ss;
        let d = i * ds;
        for x in 0..8usize {
            let x = x as i32;
            let v = (9 * (at(s, x) + at(s, x + 1)) - (at(s, x - 1) + at(s, x + 2)) + 8) >> 4;
            if d + (x as usize) < dst.len() {
                dst[d + x as usize] = crop(v);
            }
        }
    }
}

fn mspel8_v_lowpass(src: &[u8], so: usize, ss: usize, dst: &mut [u8], ds: usize, w: usize) {
    let at = |base: usize, k: i32| -> i32 {
        let idx = base as i64 + k as i64 * ss as i64;
        if idx >= 0 && (idx as usize) < src.len() {
            src[idx as usize] as i32
        } else {
            0
        }
    };
    for i in 0..w {
        let s = so + i;
        let s1 = at(s, -1);
        let s0 = at(s, 0);
        let s2 = at(s, 1);
        let s3 = at(s, 2);
        let s4 = at(s, 3);
        let s5 = at(s, 4);
        let s6 = at(s, 5);
        let s7 = at(s, 6);
        let s8 = at(s, 7);
        let s9 = at(s, 8);
        let s10 = at(s, 9);
        let vals = [
            (9 * (s0 + s2) - (s1 + s3) + 8) >> 4,
            (9 * (s2 + s3) - (s0 + s4) + 8) >> 4,
            (9 * (s3 + s4) - (s2 + s5) + 8) >> 4,
            (9 * (s4 + s5) - (s3 + s6) + 8) >> 4,
            (9 * (s5 + s6) - (s4 + s7) + 8) >> 4,
            (9 * (s6 + s7) - (s5 + s8) + 8) >> 4,
            (9 * (s7 + s8) - (s6 + s9) + 8) >> 4,
            (9 * (s8 + s9) - (s7 + s10) + 8) >> 4,
        ];
        for (r, v) in vals.iter().enumerate() {
            let o = i + r * ds;
            if o < dst.len() {
                dst[o] = crop(*v);
            }
        }
    }
}

/// One 8x8 luma MSPEL block (`put_mspel_pixels_tab[dxy]`).
fn put_mspel(
    dxy: usize,
    dst: &mut [u8],
    d_off: usize,
    d_ls: usize,
    src: &[u8],
    s_off: usize,
    s_ls: usize,
) {
    let mut half = [0u8; 64];
    let mut half_h = [0u8; 88];
    let mut half_v = [0u8; 64];
    let mut half_hv = [0u8; 64];
    let avg_block = |dst: &mut [u8], a: &[u8], b: &[u8]| {
        for y in 0..8 {
            for x in 0..8 {
                let d = d_off + y * d_ls + x;
                if d < dst.len() {
                    dst[d] = avg2(a[y * 8 + x], b[y * 8 + x], true);
                }
            }
        }
    };
    match dxy {
        0 => {
            for y in 0..8 {
                for x in 0..8 {
                    let d = d_off + y * d_ls + x;
                    let s = s_off + y * s_ls + x;
                    if d < dst.len() && s < src.len() {
                        dst[d] = src[s];
                    }
                }
            }
        }
        1 => {
            mspel8_h_lowpass(src, s_off, s_ls, &mut half, 8, 8);
            for y in 0..8 {
                for x in 0..8 {
                    let d = d_off + y * d_ls + x;
                    if d < dst.len() {
                        let s = (s_off + y * s_ls + x).min(src.len().saturating_sub(1));
                        dst[d] = avg2(src[s], half[y * 8 + x], true);
                    }
                }
            }
        }
        2 => {
            mspel8_h_lowpass(src, s_off, s_ls, dst, d_ls, 8);
        }
        3 => {
            mspel8_h_lowpass(src, s_off, s_ls, &mut half, 8, 8);
            for y in 0..8 {
                for x in 0..8 {
                    let d = d_off + y * d_ls + x;
                    if d < dst.len() {
                        let s = (s_off + y * s_ls + x + 1).min(src.len().saturating_sub(1));
                        dst[d] = avg2(src[s], half[y * 8 + x], true);
                    }
                }
            }
        }
        4 => {
            mspel8_v_lowpass(src, s_off, s_ls, dst, d_ls, 8);
        }
        5 => {
            mspel8_h_lowpass(src, s_off.saturating_sub(s_ls), s_ls, &mut half_h, 8, 11);
            mspel8_v_lowpass(src, s_off, s_ls, &mut half_v, 8, 8);
            mspel8_v_lowpass(&half_h, 8, 8, &mut half_hv, 8, 8);
            avg_block(dst, &half_v, &half_hv);
        }
        6 => {
            mspel8_h_lowpass(src, s_off.saturating_sub(s_ls), s_ls, &mut half_h, 8, 11);
            mspel8_v_lowpass(&half_h, 8, 8, dst, d_ls, 8);
        }
        _ => {
            mspel8_h_lowpass(src, s_off.saturating_sub(s_ls), s_ls, &mut half_h, 8, 11);
            mspel8_v_lowpass(src, s_off + 1, s_ls, &mut half_v, 8, 8);
            mspel8_v_lowpass(&half_h, 8, 8, &mut half_hv, 8, 8);
            avg_block(dst, &half_v, &half_hv);
        }
    }
}

// ============================================================================
// ABT IDCT (ff_simple_idct84_add / ff_simple_idct48_add, simple_idct.c)
// ============================================================================

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

const C1: i32 = 3784;
const C2: i32 = 1567;
const C3: i32 = 2896;
const C_SHIFT: i32 = 17;
const R1: i32 = 30274;
const R2: i32 = 12540;
const R3: i32 = 23170;
const R_SHIFT: i32 = 11;

/// `idctRowCondDC(row, extra_shift = 0)` (8-bit template).
fn idct_row_cond_dc(row: &mut [i32; 8]) {
    if row[1] == 0
        && row[2] == 0
        && row[3] == 0
        && row[4] == 0
        && row[5] == 0
        && row[6] == 0
        && row[7] == 0
    {
        let temp = row[0].wrapping_mul(1 << DC_SHIFT) & 0xFFFF;
        let v = (temp & 0xFFFF) as i16 as i32;
        row.iter_mut().for_each(|p| *p = v);
        return;
    }
    let mut a0 = W4.wrapping_mul(row[0]).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(row[2]));
    a1 = a1.wrapping_add(W6.wrapping_mul(row[2]));
    a2 = a2.wrapping_sub(W6.wrapping_mul(row[2]));
    a3 = a3.wrapping_sub(W2.wrapping_mul(row[2]));

    let mut b0 = W1.wrapping_mul(row[1]);
    b0 = b0.wrapping_add(W3.wrapping_mul(row[3]));
    let mut b1 = W3.wrapping_mul(row[1]);
    b1 = b1.wrapping_sub(W7.wrapping_mul(row[3]));
    let mut b2 = W5.wrapping_mul(row[1]);
    b2 = b2.wrapping_sub(W1.wrapping_mul(row[3]));
    let mut b3 = W7.wrapping_mul(row[1]);
    b3 = b3.wrapping_sub(W5.wrapping_mul(row[3]));

    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 = a0
            .wrapping_add(W4.wrapping_mul(row[4]))
            .wrapping_add(W6.wrapping_mul(row[6]));
        a1 = a1
            .wrapping_sub(W4.wrapping_mul(row[4]))
            .wrapping_sub(W2.wrapping_mul(row[6]));
        a2 = a2
            .wrapping_sub(W4.wrapping_mul(row[4]))
            .wrapping_add(W2.wrapping_mul(row[6]));
        a3 = a3
            .wrapping_add(W4.wrapping_mul(row[4]))
            .wrapping_sub(W6.wrapping_mul(row[6]));

        b0 = b0.wrapping_add(W5.wrapping_mul(row[5]));
        b0 = b0.wrapping_add(W7.wrapping_mul(row[7]));
        b1 = b1.wrapping_sub(W1.wrapping_mul(row[5]));
        b1 = b1.wrapping_sub(W5.wrapping_mul(row[7]));
        b2 = b2.wrapping_add(W7.wrapping_mul(row[5]));
        b2 = b2.wrapping_add(W3.wrapping_mul(row[7]));
        b3 = b3.wrapping_add(W3.wrapping_mul(row[5]));
        b3 = b3.wrapping_sub(W1.wrapping_mul(row[7]));
    }

    row[0] = a0.wrapping_add(b0) >> ROW_SHIFT;
    row[7] = a0.wrapping_sub(b0) >> ROW_SHIFT;
    row[1] = a1.wrapping_add(b1) >> ROW_SHIFT;
    row[6] = a1.wrapping_sub(b1) >> ROW_SHIFT;
    row[2] = a2.wrapping_add(b2) >> ROW_SHIFT;
    row[5] = a2.wrapping_sub(b2) >> ROW_SHIFT;
    row[3] = a3.wrapping_add(b3) >> ROW_SHIFT;
    row[4] = a3.wrapping_sub(b3) >> ROW_SHIFT;
    for v in row.iter_mut() {
        *v = *v as i16 as i32;
    }
}

/// `idct4col_add`.
fn idct4col_add(dest: &mut [u8], off: usize, line_size: usize, col: [i32; 4]) {
    let (a0, a1, a2, a3) = (col[0], col[1], col[2], col[3]);
    let c0 = (a0.wrapping_add(a2))
        .wrapping_mul(C3)
        .wrapping_add(1 << (C_SHIFT - 1));
    let c2 = (a0.wrapping_sub(a2))
        .wrapping_mul(C3)
        .wrapping_add(1 << (C_SHIFT - 1));
    let c1 = a1.wrapping_mul(C1).wrapping_add(a3.wrapping_mul(C2));
    let c3 = a1.wrapping_mul(C2).wrapping_sub(a3.wrapping_mul(C1));
    let out = [
        c0.wrapping_add(c1) >> C_SHIFT,
        c2.wrapping_add(c3) >> C_SHIFT,
        c2.wrapping_sub(c3) >> C_SHIFT,
        c0.wrapping_sub(c1) >> C_SHIFT,
    ];
    for (r, v) in out.iter().enumerate() {
        let o = off + r * line_size;
        if o < dest.len() {
            dest[o] = (dest[o] as i32 + v).clamp(0, 255) as u8;
        }
    }
}

/// `idct4row`.
fn idct4row(row: &mut [i32; 8]) {
    let (a0, a1, a2, a3) = (row[0], row[1], row[2], row[3]);
    let c0 = a0
        .wrapping_add(a2)
        .wrapping_mul(R3)
        .wrapping_add(1 << (R_SHIFT - 1)) as u32;
    let c2 = a0
        .wrapping_sub(a2)
        .wrapping_mul(R3)
        .wrapping_add(1 << (R_SHIFT - 1)) as u32;
    let c1 = a1.wrapping_mul(R1).wrapping_add(a3.wrapping_mul(R2)) as u32;
    let c3 = a1.wrapping_mul(R2).wrapping_sub(a3.wrapping_mul(R1)) as u32;
    row[0] = (c0.wrapping_add(c1) >> R_SHIFT) as i16 as i32;
    row[1] = (c2.wrapping_add(c3) >> R_SHIFT) as i16 as i32;
    row[2] = (c2.wrapping_sub(c3) >> R_SHIFT) as i16 as i32;
    row[3] = (c0.wrapping_sub(c1) >> R_SHIFT) as i16 as i32;
}

/// `idctSparseColAdd` for column `c` of an 8x8 block.
fn idct_sparse_col_add(
    dest: &mut [u8],
    off: usize,
    line_size: usize,
    block: &[[i32; 8]; 8],
    c: usize,
) {
    let col = |r: usize| block[r][c];
    let mut a0 = W4.wrapping_mul(col(0).wrapping_add((1 << (COL_SHIFT - 1)) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 = a0.wrapping_add(W2.wrapping_mul(col(2)));
    a1 = a1.wrapping_add(W6.wrapping_mul(col(2)));
    a2 = a2.wrapping_sub(W6.wrapping_mul(col(2)));
    a3 = a3.wrapping_sub(W2.wrapping_mul(col(2)));

    let mut b0 = W1.wrapping_mul(col(1));
    let mut b1 = W3.wrapping_mul(col(1));
    let mut b2 = W5.wrapping_mul(col(1));
    let mut b3 = W7.wrapping_mul(col(1));
    b0 = b0.wrapping_add(W3.wrapping_mul(col(3)));
    b1 = b1.wrapping_sub(W7.wrapping_mul(col(3)));
    b2 = b2.wrapping_sub(W1.wrapping_mul(col(3)));
    b3 = b3.wrapping_sub(W5.wrapping_mul(col(3)));

    if col(4) != 0 {
        a0 = a0.wrapping_add(W4.wrapping_mul(col(4)));
        a1 = a1.wrapping_sub(W4.wrapping_mul(col(4)));
        a2 = a2.wrapping_sub(W4.wrapping_mul(col(4)));
        a3 = a3.wrapping_add(W4.wrapping_mul(col(4)));
    }
    if col(5) != 0 {
        b0 = b0.wrapping_add(W5.wrapping_mul(col(5)));
        b1 = b1.wrapping_sub(W1.wrapping_mul(col(5)));
        b2 = b2.wrapping_add(W7.wrapping_mul(col(5)));
        b3 = b3.wrapping_add(W3.wrapping_mul(col(5)));
    }
    if col(6) != 0 {
        a0 = a0.wrapping_add(W6.wrapping_mul(col(6)));
        a1 = a1.wrapping_sub(W2.wrapping_mul(col(6)));
        a2 = a2.wrapping_add(W2.wrapping_mul(col(6)));
        a3 = a3.wrapping_sub(W6.wrapping_mul(col(6)));
    }
    if col(7) != 0 {
        b0 = b0.wrapping_add(W7.wrapping_mul(col(7)));
        b1 = b1.wrapping_sub(W5.wrapping_mul(col(7)));
        b2 = b2.wrapping_add(W3.wrapping_mul(col(7)));
        b3 = b3.wrapping_sub(W1.wrapping_mul(col(7)));
    }
    let out = [
        a0.wrapping_add(b0) >> COL_SHIFT,
        a1.wrapping_add(b1) >> COL_SHIFT,
        a2.wrapping_add(b2) >> COL_SHIFT,
        a3.wrapping_add(b3) >> COL_SHIFT,
        a3.wrapping_sub(b3) >> COL_SHIFT,
        a2.wrapping_sub(b2) >> COL_SHIFT,
        a1.wrapping_sub(b1) >> COL_SHIFT,
        a0.wrapping_sub(b0) >> COL_SHIFT,
    ];
    for (r, v) in out.iter().enumerate() {
        let o = off + r * line_size;
        if o < dest.len() {
            dest[o] = (dest[o] as i32 + v).clamp(0, 255) as u8;
        }
    }
}

/// `ff_simple_idct84_add`: 8x4 IDCT, 8 columns.
fn idct84_add(dest: &mut [u8], off: usize, line_size: usize, block: &[i16; 64]) {
    let mut rows = [[0i32; 8]; 8];
    for r in 0..4 {
        for x in 0..8 {
            rows[r][x] = block[r * 8 + x] as i32;
        }
        idct_row_cond_dc(&mut rows[r]);
    }
    for c in 0..8 {
        idct4col_add(
            dest,
            off + c,
            line_size,
            [rows[0][c], rows[1][c], rows[2][c], rows[3][c]],
        );
    }
}

/// `ff_simple_idct48_add`: 4x8 IDCT, 4 columns.
fn idct48_add(dest: &mut [u8], off: usize, line_size: usize, block: &[i16; 64]) {
    let mut rows = [[0i32; 8]; 8];
    for r in 0..8 {
        for x in 0..4 {
            rows[r][x] = block[r * 8 + x] as i32;
        }
        idct4row(&mut rows[r]);
    }
    for c in 0..4 {
        idct_sparse_col_add(dest, off + c, line_size, &rows, c);
    }
}

// ============================================================================
// WMV2 IDCT (wmv2dsp.c: wmv2_idct_row / wmv2_idct_col / put / add)
// ============================================================================

const WW0: i32 = 2048;
const WW1: i32 = 2841;
const WW2: i32 = 2676;
const WW3: i32 = 2408;
const WW5: i32 = 1609;
const WW6: i32 = 1108;
const WW7: i32 = 565;

#[inline]
fn mul181(x: i32) -> i32 {
    ((181u32.wrapping_mul(x as u32).wrapping_add(128)) as i32) >> 8
}

fn wmv2_idct_row(b: &mut [i16; 64], off: usize) {
    let g = |k: usize| b[off + k] as i32;
    let a1 = WW1.wrapping_mul(g(1)).wrapping_add(WW7.wrapping_mul(g(7)));
    let a7 = WW7.wrapping_mul(g(1)).wrapping_sub(WW1.wrapping_mul(g(7)));
    let a5 = WW5.wrapping_mul(g(5)).wrapping_add(WW3.wrapping_mul(g(3)));
    let a3 = WW3.wrapping_mul(g(5)).wrapping_sub(WW5.wrapping_mul(g(3)));
    let a2 = WW2.wrapping_mul(g(2)).wrapping_add(WW6.wrapping_mul(g(6)));
    let a6 = WW6.wrapping_mul(g(2)).wrapping_sub(WW2.wrapping_mul(g(6)));
    let a0 = WW0.wrapping_mul(g(0)).wrapping_add(WW0.wrapping_mul(g(4)));
    let a4 = WW0.wrapping_mul(g(0)).wrapping_sub(WW0.wrapping_mul(g(4)));

    let s1 = mul181(a1.wrapping_sub(a5).wrapping_add(a7).wrapping_sub(a3));
    let s2 = mul181(a1.wrapping_sub(a5).wrapping_sub(a7).wrapping_add(a3));

    b[off] = ((a0
        .wrapping_add(a2)
        .wrapping_add(a1)
        .wrapping_add(a5)
        .wrapping_add(1 << 7))
        >> 8) as i16;
    b[off + 1] = ((a4.wrapping_add(a6).wrapping_add(s1).wrapping_add(1 << 7)) >> 8) as i16;
    b[off + 2] = ((a4.wrapping_sub(a6).wrapping_add(s2).wrapping_add(1 << 7)) >> 8) as i16;
    b[off + 3] = ((a0
        .wrapping_sub(a2)
        .wrapping_add(a7)
        .wrapping_add(a3)
        .wrapping_add(1 << 7))
        >> 8) as i16;
    b[off + 4] = ((a0
        .wrapping_sub(a2)
        .wrapping_sub(a7)
        .wrapping_sub(a3)
        .wrapping_add(1 << 7))
        >> 8) as i16;
    b[off + 5] = ((a4.wrapping_sub(a6).wrapping_sub(s2).wrapping_add(1 << 7)) >> 8) as i16;
    b[off + 6] = ((a4.wrapping_add(a6).wrapping_sub(s1).wrapping_add(1 << 7)) >> 8) as i16;
    b[off + 7] = ((a0
        .wrapping_add(a2)
        .wrapping_sub(a1)
        .wrapping_sub(a5)
        .wrapping_add(1 << 7))
        >> 8) as i16;
}

fn wmv2_idct_col(b: &mut [i16; 64], off: usize) {
    let g = |k: usize| b[off + 8 * k] as i32;
    let a1 = WW1
        .wrapping_mul(g(1))
        .wrapping_add(WW7.wrapping_mul(g(7)))
        .wrapping_add(4)
        >> 3;
    let a7 = WW7
        .wrapping_mul(g(1))
        .wrapping_sub(WW1.wrapping_mul(g(7)))
        .wrapping_add(4)
        >> 3;
    let a5 = WW5
        .wrapping_mul(g(5))
        .wrapping_add(WW3.wrapping_mul(g(3)))
        .wrapping_add(4)
        >> 3;
    let a3 = WW3
        .wrapping_mul(g(5))
        .wrapping_sub(WW5.wrapping_mul(g(3)))
        .wrapping_add(4)
        >> 3;
    let a2 = WW2
        .wrapping_mul(g(2))
        .wrapping_add(WW6.wrapping_mul(g(6)))
        .wrapping_add(4)
        >> 3;
    let a6 = WW6
        .wrapping_mul(g(2))
        .wrapping_sub(WW2.wrapping_mul(g(6)))
        .wrapping_add(4)
        >> 3;
    let a0 = WW0.wrapping_mul(g(0)).wrapping_add(WW0.wrapping_mul(g(4))) >> 3;
    let a4 = WW0.wrapping_mul(g(0)).wrapping_sub(WW0.wrapping_mul(g(4))) >> 3;

    let s1 = mul181(a1.wrapping_sub(a5).wrapping_add(a7).wrapping_sub(a3));
    let s2 = mul181(a1.wrapping_sub(a5).wrapping_sub(a7).wrapping_add(a3));

    b[off + 8 * 0] = ((a0
        .wrapping_add(a2)
        .wrapping_add(a1)
        .wrapping_add(a5)
        .wrapping_add(1 << 13))
        >> 14) as i16;
    b[off + 8 * 1] = ((a4.wrapping_add(a6).wrapping_add(s1).wrapping_add(1 << 13)) >> 14) as i16;
    b[off + 8 * 2] = ((a4.wrapping_sub(a6).wrapping_add(s2).wrapping_add(1 << 13)) >> 14) as i16;
    b[off + 8 * 3] = ((a0
        .wrapping_sub(a2)
        .wrapping_add(a7)
        .wrapping_add(a3)
        .wrapping_add(1 << 13))
        >> 14) as i16;
    b[off + 8 * 4] = ((a0
        .wrapping_sub(a2)
        .wrapping_sub(a7)
        .wrapping_sub(a3)
        .wrapping_add(1 << 13))
        >> 14) as i16;
    b[off + 8 * 5] = ((a4.wrapping_sub(a6).wrapping_sub(s2).wrapping_add(1 << 13)) >> 14) as i16;
    b[off + 8 * 6] = ((a4.wrapping_add(a6).wrapping_sub(s1).wrapping_add(1 << 13)) >> 14) as i16;
    b[off + 8 * 7] = ((a0
        .wrapping_add(a2)
        .wrapping_sub(a1)
        .wrapping_sub(a5)
        .wrapping_add(1 << 13))
        >> 14) as i16;
}

/// `wmv2_idct_put_c`.
fn wmv2_idct_put(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut b = *block;
    for i in (0..64).step_by(8) {
        wmv2_idct_row(&mut b, i);
    }
    for i in 0..8 {
        wmv2_idct_col(&mut b, i);
    }
    for y in 0..8 {
        let o = off + y * ls;
        if o + 8 <= plane.len() {
            for x in 0..8 {
                plane[o + x] = (b[y * 8 + x] as i32).clamp(0, 255) as u8;
            }
        }
    }
}

/// `wmv2_idct_add_c`.
fn wmv2_idct_add(plane: &mut [u8], ls: usize, off: usize, block: &[i16; 64]) {
    let mut b = *block;
    for i in (0..64).step_by(8) {
        wmv2_idct_row(&mut b, i);
    }
    for i in 0..8 {
        wmv2_idct_col(&mut b, i);
    }
    for y in 0..8 {
        let o = off + y * ls;
        if o + 8 <= plane.len() {
            for x in 0..8 {
                plane[o + x] = (plane[o + x] as i32 + b[y * 8 + x] as i32).clamp(0, 255) as u8;
            }
        }
    }
}

// ============================================================================
// WMV2 decoder
// ============================================================================

pub struct Wmv2Decoder {
    s: MsCore,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    par: Option<AVCodecParameters>,

    j_type_bit: i32,
    j_type: i32,
    abt_flag: i32,
    abt_type: i32,
    abt_type_table: [i32; 6],
    per_mb_abt: i32,
    per_block_abt: i32,
    mspel_bit: i32,
    cbp_table_index: i32,
    top_left_mv_flag: i32,
    per_mb_rl_bit: i32,
    hshift: i32,
    abt_block2: [[i16; 64]; 6],
}

impl Default for Wmv2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Wmv2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            s: MsCore::new(MsVersion::Wmv2),
            queue: VecDeque::new(),
            flushed: false,
            par: None,
            j_type_bit: 0,
            j_type: 0,
            abt_flag: 0,
            abt_type: 0,
            abt_type_table: [0; 6],
            per_mb_abt: 0,
            per_block_abt: 0,
            mspel_bit: 0,
            cbp_table_index: 0,
            top_left_mv_flag: 0,
            per_mb_rl_bit: 0,
            hshift: 0,
            abt_block2: [[0; 64]; 6],
        }
    }

    /// `decode_ext_header` (wmv2dec.c).
    fn decode_ext_header(&mut self, extra: &[u8]) -> Result<(), i32> {
        if extra.len() < 4 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut padded = Vec::with_capacity(extra.len() + 64);
        padded.extend_from_slice(extra);
        padded.resize(extra.len() + 64, 0);
        let mut gb = Gd::new(&padded);
        let _fps = gb.get_bits(5);
        self.s.bit_rate = gb.get_bits(11) as i32 * 1024;
        self.mspel_bit = gb.get_bits1() as i32;
        self.s.loop_filter_flag = gb.get_bits1() as i32;
        self.abt_flag = gb.get_bits1() as i32;
        self.j_type_bit = gb.get_bits1() as i32;
        self.top_left_mv_flag = gb.get_bits1() as i32;
        self.per_mb_rl_bit = gb.get_bits1() as i32;
        let code = gb.get_bits(3) as i32;
        if code == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.s.slice_height = self.s.mb_height / code;
        Ok(())
    }

    /// `wmv2_decode_picture_header`.
    fn decode_picture_header(&mut self, gb: &mut Gd) -> i32 {
        self.s.pict_type = gb.get_bits1() as i32 + 1;
        if self.s.pict_type == AV_PICTURE_TYPE_I {
            let _code = gb.get_bits(7);
        }
        self.s.chroma_qscale = gb.get_bits(5) as i32;
        self.s.qscale = self.s.chroma_qscale;

        if self.s.qscale <= 0 {
            return AVERROR_INVALIDDATA;
        }
        if self.s.pict_type != AV_PICTURE_TYPE_I && gb.show_bits(1) != 0 {
            let mut g2 = gb.clone();
            let skip_type = g2.get_bits(2) as i32;
            let mut run = if skip_type == SKIP_TYPE_COL {
                self.s.mb_width
            } else {
                self.s.mb_height
            };
            while run > 0 {
                let block = run.min(25);
                if g2.get_bits(block) as i32 + 1 != 1 << block {
                    break;
                }
                run -= block;
            }
            if run == 0 {
                return FRAME_SKIPPED;
            }
        }
        0
    }

    /// `parse_mb_skip`.
    fn parse_mb_skip(&mut self, gb: &mut Gd) -> i32 {
        let mb_width = self.s.mb_width;
        let mb_height = self.s.mb_height;
        let mb_stride = self.s.mb_stride as usize;
        fn set(this: &mut Wmv2Decoder, mb_stride: usize, x: i32, y: i32, ty: u32) {
            let slot = y as usize * mb_stride + x as usize;
            if let Some(p) = this.s.cur.as_mut() {
                if slot < p.mb_type.len() {
                    p.mb_type[slot] = ty;
                }
            }
        }
        let skip_type = gb.get_bits(2) as i32;
        match skip_type {
            SKIP_TYPE_NONE => {
                for mb_y in 0..mb_height {
                    for mb_x in 0..mb_width {
                        set(
                            self,
                            mb_stride,
                            mb_x,
                            mb_y,
                            (MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                        );
                    }
                }
            }
            SKIP_TYPE_MPEG => {
                if gb.get_bits_left() < mb_height as i64 * mb_width as i64 {
                    return AVERROR_INVALIDDATA;
                }
                for mb_y in 0..mb_height {
                    for mb_x in 0..mb_width {
                        let skip = if gb.get_bits1() != 0 { MB_TYPE_SKIP } else { 0 };
                        set(
                            self,
                            mb_stride,
                            mb_x,
                            mb_y,
                            (skip | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                        );
                    }
                }
            }
            SKIP_TYPE_ROW => {
                for mb_y in 0..mb_height {
                    if gb.get_bits_left() < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    if gb.get_bits1() != 0 {
                        for mb_x in 0..mb_width {
                            set(
                                self,
                                mb_stride,
                                mb_x,
                                mb_y,
                                (MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                            );
                        }
                    } else {
                        if gb.get_bits_left() < mb_width as i64 {
                            return AVERROR_INVALIDDATA;
                        }
                        for mb_x in 0..mb_width {
                            let skip = if gb.get_bits1() != 0 { MB_TYPE_SKIP } else { 0 };
                            set(
                                self,
                                mb_stride,
                                mb_x,
                                mb_y,
                                (skip | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                            );
                        }
                    }
                }
            }
            _ => {
                for mb_x in 0..mb_width {
                    if gb.get_bits_left() < 1 {
                        return AVERROR_INVALIDDATA;
                    }
                    if gb.get_bits1() != 0 {
                        for mb_y in 0..mb_height {
                            set(
                                self,
                                mb_stride,
                                mb_x,
                                mb_y,
                                (MB_TYPE_SKIP | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                            );
                        }
                    } else {
                        if gb.get_bits_left() < mb_height as i64 {
                            return AVERROR_INVALIDDATA;
                        }
                        for mb_y in 0..mb_height {
                            let skip = if gb.get_bits1() != 0 { MB_TYPE_SKIP } else { 0 };
                            set(
                                self,
                                mb_stride,
                                mb_x,
                                mb_y,
                                (skip | MB_TYPE_16X16 | MB_TYPE_FORWARD_MV) as u32,
                            );
                        }
                    }
                }
            }
        }
        let mut coded_mb_count = 0i64;
        for mb_y in 0..mb_height {
            for mb_x in 0..mb_width {
                let t = self
                    .s
                    .get_mb_type(mb_y as usize * mb_stride + mb_x as usize);
                if t & MB_TYPE_SKIP as u32 == 0 {
                    coded_mb_count += 1;
                }
            }
        }
        if coded_mb_count > gb.get_bits_left() {
            return AVERROR_INVALIDDATA;
        }
        0
    }

    /// `ff_wmv2_decode_secondary_picture_header`. Returns 1 for a
    /// header-only picture (IntraX8, declined).
    fn decode_secondary_picture_header(&mut self, gb: &mut Gd) -> i32 {
        if self.s.pict_type == AV_PICTURE_TYPE_I {
            if let Some(p) = self.s.cur.as_mut() {
                let n = (self.s.mb_height * self.s.mb_stride) as usize;
                for t in p.mb_type.iter_mut().take(n) {
                    *t = 0;
                }
            }
            self.j_type = if self.j_type_bit != 0 {
                gb.get_bits1() as i32
            } else {
                0
            };
            if self.j_type == 0 {
                if self.per_mb_rl_bit != 0 {
                    self.s.per_mb_rl_table = gb.get_bits1() as i32;
                } else {
                    self.s.per_mb_rl_table = 0;
                }
                if self.s.per_mb_rl_table == 0 {
                    self.s.rl_chroma_table_index = decode012(gb);
                    self.s.rl_table_index = decode012(gb);
                }
                self.s.dc_table_index = gb.get_bits1() as i32;
                if gb.get_bits_left() * 8
                    < ((self.s.width + 15) / 16) as i64 * ((self.s.height + 15) / 16) as i64
                {
                    return AVERROR_INVALIDDATA;
                }
            }
            self.s.inter_intra_pred = false;
            self.s.no_rounding = 1;
        } else {
            self.j_type = 0;
            let ret = self.parse_mb_skip(gb);
            if ret < 0 {
                return ret;
            }
            let cbp_index = decode012(gb);
            self.cbp_table_index = cbp_table_index(self.s.qscale, cbp_index);
            if self.mspel_bit != 0 {
                self.s.mspel = gb.get_bits1() as i32;
            } else {
                self.s.mspel = 0;
            }
            if self.abt_flag != 0 {
                self.per_mb_abt = (gb.get_bits1() as i32) ^ 1;
                if self.per_mb_abt == 0 {
                    self.abt_type = decode012(gb);
                }
            }
            if self.per_mb_rl_bit != 0 {
                self.s.per_mb_rl_table = gb.get_bits1() as i32;
            } else {
                self.s.per_mb_rl_table = 0;
            }
            if self.s.per_mb_rl_table == 0 {
                self.s.rl_table_index = decode012(gb);
                self.s.rl_chroma_table_index = self.s.rl_table_index;
            }
            if gb.get_bits_left() < 2 {
                return AVERROR_INVALIDDATA;
            }
            self.s.dc_table_index = gb.get_bits1() as i32;
            self.s.mv_table_index = gb.get_bits1() as i32;
            self.s.inter_intra_pred = false;
            self.s.no_rounding ^= 1;
        }
        self.s.esc3_level_length = 0;
        self.s.esc3_run_length = 0;
        if self.j_type != 0 {
            return AVERROR_PATCHWELCOME;
        }
        0
    }

    /// `wmv2_pred_motion`: returns the predicted MV.
    fn pred_motion(&mut self, gb: &mut Gd) -> (i32, i32) {
        let wrap = self.s.b8_stride;
        let xy = self.s.block_index[0];
        let (a, b, c) = {
            let pic = self.s.cur.as_ref().unwrap();
            (pic.mv(xy - 1), pic.mv(xy - wrap), pic.mv(xy + 2 - wrap))
        };
        let diff = if self.s.mb_x != 0
            && !self.s.first_slice_line
            && self.s.mspel == 0
            && self.top_left_mv_flag != 0
        {
            (a[0] as i32 - b[0] as i32)
                .abs()
                .max((a[1] as i32 - b[1] as i32).abs())
        } else {
            0
        };
        let ty = if diff >= 8 { gb.get_bits1() as i32 } else { 2 };
        if ty == 0 {
            (a[0] as i32, a[1] as i32)
        } else if ty == 1 {
            (b[0] as i32, b[1] as i32)
        } else if self.s.first_slice_line {
            (a[0] as i32, a[1] as i32)
        } else {
            (
                mid_pred(a[0] as i32, b[0] as i32, c[0] as i32),
                mid_pred(a[1] as i32, b[1] as i32, c[1] as i32),
            )
        }
    }

    /// `wmv2_decode_motion`.
    fn decode_motion(&mut self, gb: &mut Gd, mx: &mut i32, my: &mut i32) {
        self.s.decode_motion(gb, mx, my);
        if ((*mx | *my) & 1) != 0 && self.s.mspel != 0 {
            self.hshift = gb.get_bits1() as i32;
        } else {
            self.hshift = 0;
        }
    }

    /// `wmv2_decode_inter_block`.
    fn decode_inter_block(&mut self, gb: &mut Gd, n: usize, cbp: bool) -> i32 {
        const SUB_CBP_TABLE: [i32; 3] = [2, 3, 1];
        if !cbp {
            self.s.block_last_index[n] = -1;
            return 0;
        }
        if self.per_block_abt != 0 {
            self.abt_type = decode012(gb);
        }
        self.abt_type_table[n] = self.abt_type;
        if self.abt_type != 0 {
            let scan: &[u8; 64] = if self.abt_type == 1 {
                &tables::WMV2_SCANTABLE_A
            } else {
                &tables::WMV2_SCANTABLE_B
            };
            let sub_cbp = SUB_CBP_TABLE[decode012(gb).clamp(0, 2) as usize];
            if sub_cbp & 1 != 0 {
                let ret = self.s.decode_block(gb, n, true, Some(scan));
                if ret < 0 {
                    return ret;
                }
            }
            if sub_cbp & 2 != 0 {
                let mut blk = self.abt_block2[n];
                let ret = self.s.decode_block_into(gb, n, &mut blk, true, Some(scan));
                if ret < 0 {
                    return ret;
                }
                self.abt_block2[n] = blk;
            }
            self.s.block_last_index[n] = 63;
            0
        } else {
            let scan = self.s.inter_scantable;
            self.s.decode_block(gb, n, true, Some(&scan))
        }
    }

    /// `wmv2_decode_mb`.
    fn decode_mb(&mut self, gb: &mut Gd) -> i32 {
        if self.j_type != 0 {
            return 0;
        }
        let mb_xy = (self.s.mb_y * self.s.mb_stride + self.s.mb_x) as usize;
        let mut cbp;
        if self.s.pict_type == AV_PICTURE_TYPE_P {
            if self.s.get_mb_type(mb_xy) & MB_TYPE_SKIP as u32 != 0 {
                self.s.mb_intra = false;
                self.s.block_last_index = [-1; 6];
                self.s.mv_dir = MV_DIR_FORWARD;
                self.s.mv_type = MV_TYPE_16X16;
                self.s.mv[0][0] = [0, 0];
                self.s.mb_skipped = true;
                self.hshift = 0;
                return 0;
            }
            if gb.get_bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            let code = tables().mb_non_intra[self.cbp_table_index.clamp(0, 2) as usize].get(gb, 3);
            self.s.mb_intra = ((!code & 0x40) >> 6) != 0;
            cbp = code & 0x3f;
        } else {
            self.s.mb_intra = true;
            if gb.get_bits_left() <= 0 {
                return AVERROR_INVALIDDATA;
            }
            let code = tables().msmp4_mb_i.get(gb, 2);
            cbp = 0;
            for i in 0..6 {
                let mut val = (code >> (5 - i)) & 1;
                if i < 4 {
                    let (pred, raw) = self.s.coded_block_pred(i);
                    val ^= pred;
                    self.s.set_coded_block(raw, val as u8);
                }
                cbp |= val << (5 - i);
            }
        }

        if !self.s.mb_intra {
            let (mut mx, mut my) = self.pred_motion(gb);
            if cbp != 0 {
                self.s.clear_blocks();
                if self.s.per_mb_rl_table != 0 {
                    self.s.rl_table_index = decode012(gb);
                    self.s.rl_chroma_table_index = self.s.rl_table_index;
                }
                if self.abt_flag != 0 && self.per_mb_abt != 0 {
                    self.per_block_abt = gb.get_bits1() as i32;
                    if self.per_block_abt == 0 {
                        self.abt_type = decode012(gb);
                    }
                } else {
                    self.per_block_abt = 0;
                }
            }
            self.decode_motion(gb, &mut mx, &mut my);
            self.s.mv_dir = MV_DIR_FORWARD;
            self.s.mv_type = MV_TYPE_16X16;
            self.s.mv[0][0] = [mx, my];
            for i in 0..6 {
                let ret = self.decode_inter_block(gb, i, ((cbp >> (5 - i)) & 1) != 0);
                if ret < 0 {
                    return ret;
                }
            }
        } else {
            self.s.ac_pred = gb.get_bits1() as i32;
            if self.s.inter_intra_pred {
                self.s.h263_aic_dir = tables().inter_intra.get(gb, 1);
            }
            if self.s.per_mb_rl_table != 0 && cbp != 0 {
                self.s.rl_table_index = decode012(gb);
                self.s.rl_chroma_table_index = self.s.rl_table_index;
            }
            self.s.clear_blocks();
            for i in 0..6 {
                let ret = self
                    .s
                    .decode_block(gb, i, ((cbp >> (5 - i)) & 1) != 0, None);
                if ret < 0 {
                    return ret;
                }
            }
        }
        0
    }

    fn add_block(&mut self, dst: usize, plane: usize, stride: usize, n: usize) {
        if self.s.block_last_index[n] < 0 {
            return;
        }
        let block = self.s.block[n];
        let abt = self.abt_type_table[n];
        let abt2 = self.abt_block2[n];
        let cur = self.s.cur.as_mut().unwrap();
        let p = &mut cur.planes[plane];
        match abt {
            0 => wmv2_idct_add(p, stride, dst, &block),
            1 => {
                idct84_add(p, dst, stride, &block);
                idct84_add(p, dst + 4 * stride, stride, &abt2);
            }
            _ => {
                idct48_add(p, dst, stride, &block);
                idct48_add(p, dst + 4, stride, &abt2);
            }
        }
        if abt != 0 {
            self.abt_block2[n] = [0; 64];
        }
    }

    /// `ff_wmv2_add_mb` + `ff_mpv_reconstruct_mb` for WMV2.
    fn reconstruct_mb(&mut self) {
        let mb_xy = (self.s.mb_y * self.s.mb_stride + self.s.mb_x) as usize;
        {
            let cur = self.s.cur.as_mut().unwrap();
            if mb_xy < cur.qscale.len() {
                cur.qscale[mb_xy] = self.s.qscale as i8;
            }
            let skip = if self.s.mb_skipped || !cur.reference {
                1
            } else {
                0
            };
            if mb_xy < cur.mbskip.len() {
                cur.mbskip[mb_xy] = skip;
            }
        }
        self.s.mb_skipped = false;

        let d = self.s.dest;
        let ls = self.s.linesize;
        let uvls = self.s.uvlinesize;
        if !self.s.mb_intra {
            let op = if self.s.no_rounding == 0 {
                PixOp::Put
            } else {
                PixOp::PutNoRnd
            };
            if self.s.mspel != 0 {
                self.mspel_motion(op);
            } else {
                self.s.mpv_motion(op);
            }
            for (n, plane, off, stride) in [
                (0usize, 0usize, d[0], ls),
                (1, 0, d[0] + 8, ls),
                (2, 0, d[0] + 8 * ls, ls),
                (3, 0, d[0] + 8 * ls + 8, ls),
                (4, 1, d[1], uvls),
                (5, 2, d[2], uvls),
            ] {
                self.add_block(off, plane, stride, n);
            }
        } else {
            let q = self.s.qscale;
            let cq = self.s.chroma_qscale;
            let mut block = self.s.block;
            for (n, qs) in [(0usize, q), (1, q), (2, q), (3, q), (4, cq), (5, cq)] {
                self.s.dct_unquantize_intra(&mut block[n], n, qs);
            }
            let cur = self.s.cur.as_mut().unwrap();
            let [p0, p1, p2] = &mut cur.planes;
            for (n, plane, off) in [
                (0usize, 0usize, d[0]),
                (1, 0, d[0] + 8),
                (2, 0, d[0] + 8 * ls),
                (3, 0, d[0] + 8 * ls + 8),
                (4, 1, d[1]),
                (5, 2, d[2]),
            ] {
                let p: &mut [u8] = match plane {
                    0 => p0,
                    1 => p1,
                    _ => p2,
                };
                let stride = if plane == 0 { ls } else { uvls };
                wmv2_idct_put(p, stride, off, &block[n]);
            }
        }
    }

    /// `ff_mspel_motion` (WMV2 quarter-pel luma + half-pel chroma).
    fn mspel_motion(&mut self, op: PixOp) {
        let linesize = self.s.linesize;
        let uvlinesize = self.s.uvlinesize;
        let motion_x = self.s.mv[0][0][0];
        let motion_y = self.s.mv[0][0][1];
        let mut dxy = (((motion_y & 1) << 1) | (motion_x & 1)) as usize;
        dxy = 2 * dxy + self.hshift.clamp(0, 1) as usize;
        let mut src_x = self.s.mb_x * 16 + (motion_x >> 1);
        let mut src_y = self.s.mb_y * 16 + (motion_y >> 1);
        let h_edge = self.s.h_edge_pos;
        let v_edge = self.s.v_edge_pos;
        src_x = clip_i32(src_x, -16, self.s.width);
        src_y = clip_i32(src_y, -16, self.s.height);
        if src_x <= -16 || src_x >= self.s.width {
            dxy &= !3;
        }
        if src_y <= -16 || src_y >= self.s.height {
            dxy &= !4;
        }
        let dest = self.s.dest;
        let emu = src_x < 1 || src_y < 1 || src_x + 17 >= h_edge || src_y + 17 >= v_edge;
        let mut ebuf = if emu { vec![0u8; 19 * 19] } else { Vec::new() };
        if emu {
            emulated_edge_mc(
                &mut ebuf,
                19,
                &self.s.last.as_ref().unwrap().planes[0],
                linesize,
                0,
                19,
                19,
                src_x - 1,
                src_y - 1,
                h_edge,
                v_edge,
            );
        }
        let base = (src_y as i64 * linesize as i64 + src_x as i64).max(0) as usize;
        let last = self.s.last.as_ref().unwrap();
        let cur = self.s.cur.as_mut().unwrap();
        for (i, (bx, by)) in [(0usize, 0usize), (8, 0), (0, 8), (8, 8)]
            .iter()
            .enumerate()
        {
            let d = dest[0] + (i & 1) * 8 + (i >> 1) * 8 * linesize;
            if emu {
                put_mspel(
                    dxy,
                    &mut cur.planes[0],
                    d,
                    linesize,
                    &ebuf,
                    by * 19 + bx,
                    19,
                );
            } else {
                put_mspel(
                    dxy,
                    &mut cur.planes[0],
                    d,
                    linesize,
                    &last.planes[0],
                    base + by * linesize + bx,
                    linesize,
                );
            }
        }

        let mut cdxy = 0usize;
        if (motion_x & 3) != 0 {
            cdxy |= 1;
        }
        if (motion_y & 3) != 0 {
            cdxy |= 2;
        }
        let mx = motion_x >> 2;
        let my = motion_y >> 2;
        let mut csrc_x = self.s.mb_x * 8 + mx;
        let mut csrc_y = self.s.mb_y * 8 + my;
        csrc_x = clip_i32(csrc_x, -8, self.s.width >> 1);
        if csrc_x == (self.s.width >> 1) {
            cdxy &= !1;
        }
        csrc_y = clip_i32(csrc_y, -8, self.s.height >> 1);
        if csrc_y == (self.s.height >> 1) {
            cdxy &= !2;
        }
        let coff = (csrc_y as i64 * uvlinesize as i64 + csrc_x as i64).max(0) as usize;
        // C can read before the chroma plane here when the luma block did not
        // need emulation; we clamp instead (never panics, differs only in
        // that undefined-behaviour corner).
        for p in 1..3 {
            let dst = if p == 1 {
                &mut cur.planes[1]
            } else {
                &mut cur.planes[2]
            };
            if emu {
                let mut cbuf = vec![0u8; 9 * 9];
                emulated_edge_mc(
                    &mut cbuf,
                    9,
                    &last.planes[p],
                    uvlinesize,
                    0,
                    9,
                    9,
                    csrc_x,
                    csrc_y,
                    h_edge >> 1,
                    v_edge >> 1,
                );
                pix_op8(op, cdxy, dst, dest[p], uvlinesize, &cbuf, 0, 9, 8);
            } else {
                pix_op8(
                    op,
                    cdxy,
                    dst,
                    dest[p],
                    uvlinesize,
                    &last.planes[p],
                    coff,
                    uvlinesize,
                    8,
                );
            }
        }
    }

    /// `decode_slice` for WMV2 (h263dec.c generic loop).
    fn decode_slice(&mut self, gb: &mut Gd) -> i32 {
        self.s.first_slice_line = true;
        self.s.resync_mb_x = self.s.mb_x;
        self.s.resync_mb_y = self.s.mb_y;
        self.s.set_qscale(self.s.qscale);

        while self.s.mb_y < self.s.mb_height {
            if self.s.resync_mb_y + self.s.slice_height == self.s.mb_y {
                return 0;
            }
            self.s.init_block_index();
            while self.s.mb_x < self.s.mb_width {
                self.s.update_block_index();
                if self.s.resync_mb_x == self.s.mb_x && self.s.resync_mb_y + 1 == self.s.mb_y {
                    self.s.first_slice_line = false;
                }
                let ret = self.decode_mb(gb);
                let mb_xy = self.s.mb_y * self.s.mb_stride + self.s.mb_x;
                if !self.s.mb_intra {
                    self.s.clean_intra_table_entries(mb_xy);
                } else if (mb_xy as usize) < self.s.mbintra_table.len() {
                    self.s.mbintra_table[mb_xy as usize] = 1;
                }
                self.s.update_motion_val();
                if ret < 0 {
                    return AVERROR_INVALIDDATA;
                }
                self.reconstruct_mb();
                if self.s.loop_filter_flag != 0 {
                    self.s.h263_loop_filter();
                }
                self.s.mb_x += 1;
            }
            self.s.mb_x = 0;
            self.s.mb_y += 1;
        }
        0
    }

    fn frame_from_pic(&self, pic: &Pic) -> AVFrame {
        let w = self.s.width as usize;
        let h = self.s.height as usize;
        let cw = (w + 1) / 2;
        let ch = (h + 1) / 2;
        let mut out: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for p in 0..3 {
            let (pw, ph) = if p == 0 { (w, h) } else { (cw, ch) };
            let mut plane = vec![0u8; pw * ph];
            let ls = if p == 0 { pic.linesize } else { pic.uvlinesize };
            let rows = ph.min(pic.height as usize >> usize::from(p > 0));
            for y in 0..rows {
                let n = pw.min(ls);
                plane[y * pw..y * pw + n].copy_from_slice(&pic.planes[p][y * ls..y * ls + n]);
            }
            out[p] = plane;
        }
        let mut frame = AVFrame::new();
        frame.width = self.s.width;
        frame.height = self.s.height;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out[0]));
        frame.linesize[0] = w as i32;
        frame.buf[1] = Some(AVBuffer::from_bytes(&out[1]));
        frame.linesize[1] = cw as i32;
        frame.buf[2] = Some(AVBuffer::from_bytes(&out[2]));
        frame.linesize[2] = cw as i32;
        frame
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<bool, i32> {
        if data.is_empty() {
            return Ok(false);
        }
        let mut buf = Vec::with_capacity(data.len() + 64);
        buf.extend_from_slice(data);
        buf.resize(data.len() + 64, 0);
        let mut gb = Gd::new(&buf);

        let ret = self.decode_picture_header(&mut gb);
        if ret == FRAME_SKIPPED {
            return Ok(false);
        }
        if ret < 0 {
            return Err(ret);
        }
        if !self.s.context_initialized {
            return Err(AVERROR_INVALIDDATA);
        }
        self.s.frame_start();
        self.s.mb_x = 0;
        self.s.mb_y = 0;
        let ret = self.decode_secondary_picture_header(&mut gb);
        if ret < 0 {
            return Err(ret);
        }
        let mut slice_ret = self.decode_slice(&mut gb);
        while self.s.mb_y < self.s.mb_height {
            if self.s.slice_height == 0
                || self.s.mb_x != 0
                || slice_ret < 0
                || (self.s.mb_y % self.s.slice_height) != 0
                || gb.get_bits_left() < 0
            {
                break;
            }
            if self.decode_slice(&mut gb) < 0 {
                slice_ret = AVERROR_INVALIDDATA;
            }
        }
        let _ = slice_ret;
        Ok(true)
    }
}

impl Decoder for Wmv2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        if par.width <= 0 || par.height <= 0 || par.width > 32768 || par.height > 32768 {
            return Err(AVERROR_INVALIDDATA);
        }
        if par.format >= 0 && par.format != AV_PIX_FMT_YUV420P {
            return Err(AVERROR_INVALIDDATA);
        }
        self.s.width = par.width;
        self.s.height = par.height;
        self.s.init_context_frame(par.width, par.height);
        self.s.slice_height = self.s.mb_height;
        self.decode_ext_header(&par.extradata)?;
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
                match self.decode_packet(pkt.data()) {
                    Ok(true) => {
                        let pic = self.s.cur.as_ref().unwrap();
                        let f = self.frame_from_pic(pic);
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(false) => Ok(()),
                    Err(e) => Err(e),
                }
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
        self.s.cur = None;
        self.s.last = None;
        self.s.mb_x = 0;
        self.s.mb_y = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WMV2
    }

    fn name(&self) -> &'static str {
        "wmv2"
    }
}
