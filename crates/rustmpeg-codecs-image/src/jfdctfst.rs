//! Independent JPEG Group fast AAN forward DCT — port of
//! `libavcodec/jfdctfst.c` (`ff_fdct_ifast` and `ff_fdct_ifast248`).
//!
//! Integer arithmetic follows the C `int` (32-bit) operations with
//! two's-complement wrapping (the C build defines this via `-fwrapv` on
//! x86-64; Rust uses `wrapping_*`). Stores into the `int16_t` block truncate
//! exactly like the C assignments.

// The C reference uses tmp0..tmp13 and DCTSIZE*n indexing; keep it literal.
#![allow(
    clippy::similar_names,
    clippy::cast_possible_truncation,
    clippy::erasing_op,
    clippy::identity_op
)]

const DCTSIZE: usize = 8;
const CONST_BITS: i32 = 8;

const FIX_0_382683433: i32 = 98;
const FIX_0_541196100: i32 = 139;
const FIX_0_707106781: i32 = 181;
const FIX_1_306562965: i32 = 334;

/// `MULTIPLY(var,const)`: `(int16_t)((var * const) >> CONST_BITS)`.
#[inline]
fn multiply(var: i32, c: i32) -> i32 {
    i32::from((var.wrapping_mul(c) >> CONST_BITS) as i16)
}

/// `row_fdct()`: pass 1 over the eight rows (in place).
fn row_fdct(data: &mut [i16; 64]) {
    for row in 0..DCTSIZE {
        let o = row * DCTSIZE;
        let d0 = i32::from(data[o]);
        let d1 = i32::from(data[o + 1]);
        let d2 = i32::from(data[o + 2]);
        let d3 = i32::from(data[o + 3]);
        let d4 = i32::from(data[o + 4]);
        let d5 = i32::from(data[o + 5]);
        let d6 = i32::from(data[o + 6]);
        let d7 = i32::from(data[o + 7]);

        let tmp0 = d0.wrapping_add(d7);
        let tmp7 = d0.wrapping_sub(d7);
        let tmp1 = d1.wrapping_add(d6);
        let tmp6 = d1.wrapping_sub(d6);
        let tmp2 = d2.wrapping_add(d5);
        let tmp5 = d2.wrapping_sub(d5);
        let tmp3 = d3.wrapping_add(d4);
        let tmp4 = d3.wrapping_sub(d4);

        // Even part
        let tmp10 = tmp0.wrapping_add(tmp3);
        let tmp13 = tmp0.wrapping_sub(tmp3);
        let tmp11 = tmp1.wrapping_add(tmp2);
        let tmp12 = tmp1.wrapping_sub(tmp2);

        data[o] = (tmp10.wrapping_add(tmp11)) as i16;
        data[o + 4] = (tmp10.wrapping_sub(tmp11)) as i16;

        let z1 = multiply(tmp12.wrapping_add(tmp13), FIX_0_707106781);
        data[o + 2] = (tmp13.wrapping_add(z1)) as i16;
        data[o + 6] = (tmp13.wrapping_sub(z1)) as i16;

        // Odd part
        let tmp10 = tmp4.wrapping_add(tmp5);
        let tmp11 = tmp5.wrapping_add(tmp6);
        let tmp12 = tmp6.wrapping_add(tmp7);

        let z5 = multiply(tmp10.wrapping_sub(tmp12), FIX_0_382683433);
        let z2 = multiply(tmp10, FIX_0_541196100).wrapping_add(z5);
        let z4 = multiply(tmp12, FIX_1_306562965).wrapping_add(z5);
        let z3 = multiply(tmp11, FIX_0_707106781);

        let z11 = tmp7.wrapping_add(z3);
        let z13 = tmp7.wrapping_sub(z3);

        data[o + 5] = (z13.wrapping_add(z2)) as i16;
        data[o + 3] = (z13.wrapping_sub(z2)) as i16;
        data[o + 1] = (z11.wrapping_add(z4)) as i16;
        data[o + 7] = (z11.wrapping_sub(z4)) as i16;
    }
}

/// `ff_fdct_ifast()`: forward DCT on one 8x8 block of samples.
pub fn ff_fdct_ifast(data: &mut [i16; 64]) {
    row_fdct(data);

    // Pass 2: process columns.
    for col in 0..DCTSIZE {
        let d0 = i32::from(data[DCTSIZE * 0 + col]);
        let d1 = i32::from(data[DCTSIZE * 1 + col]);
        let d2 = i32::from(data[DCTSIZE * 2 + col]);
        let d3 = i32::from(data[DCTSIZE * 3 + col]);
        let d4 = i32::from(data[DCTSIZE * 4 + col]);
        let d5 = i32::from(data[DCTSIZE * 5 + col]);
        let d6 = i32::from(data[DCTSIZE * 6 + col]);
        let d7 = i32::from(data[DCTSIZE * 7 + col]);

        let tmp0 = d0.wrapping_add(d7);
        let tmp7 = d0.wrapping_sub(d7);
        let tmp1 = d1.wrapping_add(d6);
        let tmp6 = d1.wrapping_sub(d6);
        let tmp2 = d2.wrapping_add(d5);
        let tmp5 = d2.wrapping_sub(d5);
        let tmp3 = d3.wrapping_add(d4);
        let tmp4 = d3.wrapping_sub(d4);

        // Even part
        let tmp10 = tmp0.wrapping_add(tmp3);
        let tmp13 = tmp0.wrapping_sub(tmp3);
        let tmp11 = tmp1.wrapping_add(tmp2);
        let tmp12 = tmp1.wrapping_sub(tmp2);

        data[DCTSIZE * 0 + col] = (tmp10.wrapping_add(tmp11)) as i16;
        data[DCTSIZE * 4 + col] = (tmp10.wrapping_sub(tmp11)) as i16;

        let z1 = multiply(tmp12.wrapping_add(tmp13), FIX_0_707106781);
        data[DCTSIZE * 2 + col] = (tmp13.wrapping_add(z1)) as i16;
        data[DCTSIZE * 6 + col] = (tmp13.wrapping_sub(z1)) as i16;

        // Odd part
        let tmp10 = tmp4.wrapping_add(tmp5);
        let tmp11 = tmp5.wrapping_add(tmp6);
        let tmp12 = tmp6.wrapping_add(tmp7);

        let z5 = multiply(tmp10.wrapping_sub(tmp12), FIX_0_382683433);
        let z2 = multiply(tmp10, FIX_0_541196100).wrapping_add(z5);
        let z4 = multiply(tmp12, FIX_1_306562965).wrapping_add(z5);
        let z3 = multiply(tmp11, FIX_0_707106781);

        let z11 = tmp7.wrapping_add(z3);
        let z13 = tmp7.wrapping_sub(z3);

        data[DCTSIZE * 5 + col] = (z13.wrapping_add(z2)) as i16;
        data[DCTSIZE * 3 + col] = (z13.wrapping_sub(z2)) as i16;
        data[DCTSIZE * 1 + col] = (z11.wrapping_add(z4)) as i16;
        data[DCTSIZE * 7 + col] = (z11.wrapping_sub(z4)) as i16;
    }
}

/// `ff_fdct_ifast248()`: forward 2-4-8 DCT on one block.
pub fn ff_fdct_ifast248(data: &mut [i16; 64]) {
    row_fdct(data);

    // Pass 2: process columns.
    for col in 0..DCTSIZE {
        let d0 = i32::from(data[DCTSIZE * 0 + col]);
        let d1 = i32::from(data[DCTSIZE * 1 + col]);
        let d2 = i32::from(data[DCTSIZE * 2 + col]);
        let d3 = i32::from(data[DCTSIZE * 3 + col]);
        let d4 = i32::from(data[DCTSIZE * 4 + col]);
        let d5 = i32::from(data[DCTSIZE * 5 + col]);
        let d6 = i32::from(data[DCTSIZE * 6 + col]);
        let d7 = i32::from(data[DCTSIZE * 7 + col]);

        let tmp0 = d0.wrapping_add(d1);
        let tmp1 = d2.wrapping_add(d3);
        let tmp2 = d4.wrapping_add(d5);
        let tmp3 = d6.wrapping_add(d7);
        let tmp4 = d0.wrapping_sub(d1);
        let tmp5 = d2.wrapping_sub(d3);
        let tmp6 = d4.wrapping_sub(d5);
        let tmp7 = d6.wrapping_sub(d7);

        // Even part
        let tmp10 = tmp0.wrapping_add(tmp3);
        let tmp11 = tmp1.wrapping_add(tmp2);
        let tmp12 = tmp1.wrapping_sub(tmp2);
        let tmp13 = tmp0.wrapping_sub(tmp3);

        data[DCTSIZE * 0 + col] = (tmp10.wrapping_add(tmp11)) as i16;
        data[DCTSIZE * 4 + col] = (tmp10.wrapping_sub(tmp11)) as i16;

        let z1 = multiply(tmp12.wrapping_add(tmp13), FIX_0_707106781);
        data[DCTSIZE * 2 + col] = (tmp13.wrapping_add(z1)) as i16;
        data[DCTSIZE * 6 + col] = (tmp13.wrapping_sub(z1)) as i16;

        let tmp10 = tmp4.wrapping_add(tmp7);
        let tmp11 = tmp5.wrapping_add(tmp6);
        let tmp12 = tmp5.wrapping_sub(tmp6);
        let tmp13 = tmp4.wrapping_sub(tmp7);

        data[DCTSIZE * 1 + col] = (tmp10.wrapping_add(tmp11)) as i16;
        data[DCTSIZE * 5 + col] = (tmp10.wrapping_sub(tmp11)) as i16;

        let z1 = multiply(tmp12.wrapping_add(tmp13), FIX_0_707106781);
        data[DCTSIZE * 3 + col] = (tmp13.wrapping_add(z1)) as i16;
        data[DCTSIZE * 7 + col] = (tmp13.wrapping_sub(z1)) as i16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_block() {
        // A constant block only produces a DC term.
        let mut b = [0i16; 64];
        for v in &mut b {
            *v = 40;
        }
        ff_fdct_ifast(&mut b);
        // AAN scaling: the DC term is 8x per pass (64x overall).
        assert_eq!(b[0], 40 * 64);
        assert!(b[1..].iter().all(|&v| v == 0));
    }

    #[test]
    fn roundtrip_shape_never_panics() {
        for k in 0..256 {
            let mut b = [0i16; 64];
            for (i, v) in b.iter_mut().enumerate() {
                *v = ((i * 37 + k * 11) as i32 - 1024) as i16;
            }
            ff_fdct_ifast(&mut b);
            let mut c = b;
            ff_fdct_ifast248(&mut c);
        }
    }
}
