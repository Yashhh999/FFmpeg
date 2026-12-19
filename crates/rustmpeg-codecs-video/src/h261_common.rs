//! H.261 common code - literal port of `libavcodec/h261.c`
//! (FFmpeg release/9.1): the 8x8 loop filter applied to intra blocks whose
//! `MB_TYPE_H261_FIL` bit is set.
//!
//! The C version works on raw `dest[]` pointers; the safe port takes plane
//! slices plus the plane offset, and every read/write is bounds-checked
//! (out-of-range accesses are dropped instead of corrupting memory), so a
//! truncated/short plane can never panic.

/// `MB_TYPE_H261_FIL` (`MB_TYPE_CODEC_SPECIFIC`, 1 << 9).
pub const MB_TYPE_H261_FIL: i32 = 1 << 9;

/// `h261_loop_filter()`: in-place 8x8 filter at `offset` in `plane`.
fn h261_loop_filter(plane: &mut [u8], offset: usize, stride: usize) {
    #[inline]
    fn get(plane: &[u8], i: usize) -> i32 {
        plane.get(i).copied().unwrap_or(0) as i32
    }
    #[inline]
    fn put(plane: &mut [u8], i: usize, v: i32) {
        if let Some(p) = plane.get_mut(i) {
            *p = v as u8; // C assignment to uint8_t truncates
        }
    }

    let mut temp = [0i32; 64];

    for x in 0..8 {
        temp[x] = 4 * get(plane, offset + x);
        temp[x + 7 * 8] = 4 * get(plane, offset + x + 7 * stride);
    }
    for y in 1..7 {
        for x in 0..8 {
            let xy = offset + y * stride + x;
            let yz = y * 8 + x;
            temp[yz] = get(plane, xy - stride) + 2 * get(plane, xy) + get(plane, xy + stride);
        }
    }

    for y in 0..8 {
        put(plane, offset + y * stride, (temp[y * 8] + 2) >> 2);
        put(plane, offset + y * stride + 7, (temp[y * 8 + 7] + 2) >> 2);
        for x in 1..7 {
            let xy = offset + y * stride + x;
            let yz = y * 8 + x;
            put(plane, xy, (temp[yz - 1] + 2 * temp[yz] + temp[yz + 1] + 8) >> 4);
        }
    }
}

/// `ff_h261_loop_filter()`: filter the 16x16 luma block at the start of
/// `dest_y` and the two 8x8 chroma blocks when `mtype` has
/// [`MB_TYPE_H261_FIL`] set.
pub fn ff_h261_loop_filter(
    dest_y: &mut [u8],
    dest_cb: &mut [u8],
    dest_cr: &mut [u8],
    linesize: usize,
    uvlinesize: usize,
    mtype: i32,
) {
    if mtype & MB_TYPE_H261_FIL == 0 {
        return;
    }

    h261_loop_filter(dest_y, 0, linesize);
    h261_loop_filter(dest_y, 8, linesize);
    h261_loop_filter(dest_y, 8 * linesize, linesize);
    h261_loop_filter(dest_y, 8 * linesize + 8, linesize);
    h261_loop_filter(dest_cb, 0, uvlinesize);
    h261_loop_filter(dest_cr, 0, uvlinesize);
}
