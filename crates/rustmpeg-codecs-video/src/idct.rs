//! FFmpeg simple IDCT (8-bit, IN_IDCT_DEPTH=16) — exact integer port
//! of `libavcodec/simple_idct_template.c` RowCondDC + SparseCol paths.
//! `idct_put` writes (clipped) pixels; `idct_add` accumulates.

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

fn idct_row(row: &mut [i32; 8]) {
    // DC-only fast path (ROW0_COND_DC semantics, extra_shift=0)
    if row[1] == 0 && row[2] == 0 && row[3] == 0 && row[4] == 0 && row[5] == 0 && row[6] == 0 && row[7] == 0 {
        let temp = (row[0] * (1 << DC_SHIFT)) & 0xFFFF;
        let t = temp as i32;
        let v = (t & 0xFFFF) as i16 as i32;
        row.iter_mut().for_each(|p| *p = v);
        return;
    }
    let mut a0 = W4 * row[0] + (1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 += W2 * row[2];
    a1 += W6 * row[2];
    a2 -= W6 * row[2];
    a3 -= W2 * row[2];

    let mut b0 = W1 * row[1];
    b0 += W3 * row[3];
    let mut b1 = W3 * row[1];
    b1 += -W7 * row[3];
    let mut b2 = W5 * row[1];
    b2 += -W1 * row[3];
    let mut b3 = W7 * row[1];
    b3 += -W5 * row[3];

    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 += W4 * row[4] + W6 * row[6];
        a1 += -W4 * row[4] - W2 * row[6];
        a2 += -W4 * row[4] + W2 * row[6];
        a3 += W4 * row[4] - W6 * row[6];

        b0 += W5 * row[5];
        b0 += W7 * row[7];
        b1 += -W1 * row[5];
        b1 += -W5 * row[7];
        b2 += W7 * row[5];
        b2 += W3 * row[7];
        b3 += W3 * row[5];
        b3 += -W1 * row[7];
    }

    let r0 = row[0];
    let _ = r0;
    row[0] = (a0 + b0) >> ROW_SHIFT;
    row[7] = (a0 - b0) >> ROW_SHIFT;
    row[1] = (a1 + b1) >> ROW_SHIFT;
    row[6] = (a1 - b1) >> ROW_SHIFT;
    row[2] = (a2 + b2) >> ROW_SHIFT;
    row[5] = (a2 - b2) >> ROW_SHIFT;
    row[3] = (a3 + b3) >> ROW_SHIFT;
    row[4] = (a3 - b3) >> ROW_SHIFT;
}

/// Column transform core: returns the 8 (a±b) sums for column `col`
/// (block laid out row-major, column elements at stride 8).
fn idct_col_sums(block: &[i32; 64], c: usize) -> [i32; 8] {
    let col = |r: usize| block[r * 8 + c];
    let mut a0 = W4 * (col(0) + ((1 << (COL_SHIFT - 1)) / W4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += W2 * col(2);
    a1 += W6 * col(2);
    a2 += -W6 * col(2);
    a3 += -W2 * col(2);

    let mut b0 = W1 * col(1);
    let mut b1 = W3 * col(1);
    let mut b2 = W5 * col(1);
    let mut b3 = W7 * col(1);
    b0 += W3 * col(3);
    b1 += -W7 * col(3);
    b2 += -W1 * col(3);
    b3 += -W5 * col(3);

    if col(4) != 0 {
        a0 += W4 * col(4);
        a1 += -W4 * col(4);
        a2 += -W4 * col(4);
        a3 += W4 * col(4);
    }
    if col(5) != 0 {
        b0 += W5 * col(5);
        b1 += -W1 * col(5);
        b2 += W7 * col(5);
        b3 += W3 * col(5);
    }
    if col(6) != 0 {
        a0 += W6 * col(6);
        a1 += -W2 * col(6);
        a2 += W2 * col(6);
        a3 += -W6 * col(6);
    }
    if col(7) != 0 {
        b0 += W7 * col(7);
        b1 += -W5 * col(7);
        b2 += W3 * col(7);
        b3 += -W1 * col(7);
    }
    [
        (a0 + b0) >> COL_SHIFT,
        (a1 + b1) >> COL_SHIFT,
        (a2 + b2) >> COL_SHIFT,
        (a3 + b3) >> COL_SHIFT,
        (a3 - b3) >> COL_SHIFT,
        (a2 - b2) >> COL_SHIFT,
        (a1 - b1) >> COL_SHIFT,
        (a0 - b0) >> COL_SHIFT,
    ]
}

/// In-place 8x8 IDCT (ff_simple_idct): rows then columns.
pub fn idct(block: &mut [i32; 64]) {
    for i in 0..8 {
        let mut row = [0i32; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    let mut out = [0i32; 64];
    for c in 0..8 {
        let s = idct_col_sums(block, c);
        for r in 0..8 {
            out[r * 8 + c] = s[r];
        }
    }
    *block = out;
}

/// ff_simple_idct_put: IDCT the block and store clipped pixels.
pub fn idct_put(dst: &mut [u8], stride: usize, block: &[i16]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = block[i] as i32;
    }
    idct(&mut b);
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = b[y * 8 + x].clamp(0, 255) as u8;
        }
    }
}

/// ff_simple_idct_add: IDCT and accumulate (with clip) onto dst.
pub fn idct_add(dst: &mut [u8], stride: usize, block: &[i16]) {
    let mut b = [0i32; 64];
    for i in 0..64 {
        b[i] = block[i] as i32;
    }
    idct(&mut b);
    for y in 0..8 {
        for x in 0..8 {
            let o = y * stride + x;
            dst[o] = (dst[o] as i32 + b[y * 8 + x]).clamp(0, 255) as u8;
        }
    }
}

/// Clear a block (BlockDSP clear_block).
pub fn clear_block(block: &mut [i16]) {
    block.fill(0);
}
