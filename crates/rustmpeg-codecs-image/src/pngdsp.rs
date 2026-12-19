//! PNG filters - port of `libavcodec/pngdsp.c`.
//!
//! Two helpers used by the PNG decoder:
//! * `add_bytes_l2_c` - byte-wise `dst = src1 + src2` done a native word at
//!   a time with the classic `((a & 0x7f..) + (b & 0x7f..)) ^ ((a ^ b) & 0x80..)`
//!   trick, then a byte tail.
//! * `ff_png_add_paeth_prediction` - the PAETH reconstruction step.
//!
//! The C PAETH step indexes `dst[i - bpp]` and `top[i - bpp]`, i.e. bytes
//! *before* both rows. The port therefore takes the whole buffers plus the row
//! positions inside them; every C pointer access maps to one buffer index and
//! nothing outside the slices is ever touched.

/// `paeth` predictor from the C function.
#[inline]
fn paeth(a: i32, b: i32, c: i32) -> i32 {
    let p = b - c;
    let pc = a - c;
    let pa = p.abs();
    let pb = pc.abs();
    let pc = (p + pc).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// `add_bytes_l2_c(dst, src1, src2, w)`. `w` is clamped to the shortest slice
/// (the C caller guarantees the buffers are at least `w` bytes).
pub fn add_bytes_l2(dst: &mut [u8], src1: &[u8], src2: &[u8], w: usize) {
    let w = w.min(dst.len()).min(src1.len()).min(src2.len());
    const WORD: usize = core::mem::size_of::<u64>();
    // pb_7f / pb_80 for a 64-bit native word.
    const PB_7F: u64 = (!0u64 / 255) * 0x7f;
    const PB_80: u64 = (!0u64 / 255) * 0x80;
    let mut i = 0usize;
    while i + WORD <= w {
        let a = u64::from_ne_bytes(src1[i..i + WORD].try_into().unwrap());
        let b = u64::from_ne_bytes(src2[i..i + WORD].try_into().unwrap());
        let v = ((a & PB_7F).wrapping_add(b & PB_7F)) ^ ((a ^ b) & PB_80);
        dst[i..i + WORD].copy_from_slice(&v.to_ne_bytes());
        i += WORD;
    }
    while i < w {
        dst[i] = src1[i].wrapping_add(src2[i]);
        i += 1;
    }
}

/// `ff_png_add_paeth_prediction(dst, src, top, w, bpp)` where `dst` is
/// `dst_buf[dst_pos..]` and `top` is `top_buf[top_pos..]`. Accesses outside
/// the slices (possible only for malformed arguments) are skipped instead of
/// reading out of bounds.
pub fn add_paeth_prediction(
    dst_buf: &mut [u8],
    dst_pos: usize,
    src: &[u8],
    top_buf: &[u8],
    top_pos: usize,
    w: usize,
    bpp: usize,
) {
    for i in 0..w {
        let (Some(di), Some(wr), Some(ti), Some(tpi)) = (
            dst_pos.checked_add(i).and_then(|p| p.checked_sub(bpp)),
            dst_pos.checked_add(i),
            top_pos.checked_add(i),
            top_pos.checked_add(i).and_then(|p| p.checked_sub(bpp)),
        ) else {
            continue;
        };
        let (Some(&a), Some(&b), Some(&c), Some(&s), true) = (
            dst_buf.get(di),
            top_buf.get(ti),
            top_buf.get(tpi),
            src.get(i),
            wr < dst_buf.len(),
        ) else {
            continue;
        };
        dst_buf[wr] = (paeth(i32::from(a), i32::from(b), i32::from(c)) as u8).wrapping_add(s);
    }
}
