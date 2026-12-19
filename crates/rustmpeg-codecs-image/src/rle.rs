//! RLE encoder helpers - literal port of `libavcodec/rle.c`.
//!
//! `ff_rle_count_pixels` and `ff_rle_encode` are shared by the RLE-capable
//! image encoders (TGA, SGI, ...). The C code works on raw pointers; here the
//! same byte arithmetic is expressed over slices with the exact same loop
//! structure and the exact same `-1` overflow sentinels.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]

/// Count up to 127 consecutive pixels which are either all the same or all
/// differ from the previous and next pixels.
///
/// `start` is the first pixel (at least `len * bpp` bytes for a well-formed
/// call); `len` is the maximum number of pixels to inspect; `bpp` bytes per
/// pixel; `same` selects identical (`true`) or differing (`false`) runs.
///
/// Port of `ff_rle_count_pixels()`. Truncated input simply stops the scan -
/// the C code would read out of bounds there, the Rust port never panics.
#[must_use]
pub fn ff_rle_count_pixels(start: &[u8], len: i32, bpp: i32, same: bool) -> i32 {
    let mut count: i32 = 1;

    if bpp <= 0 {
        return count;
    }
    let bpp = bpp as usize;
    // C: for (pos = start + bpp; count < FFMIN(127, len); pos += bpp, count++)
    let limit = 127.min(len);
    let mut pos = bpp;
    while count < limit {
        // memcmp(pos - bpp, pos, bpp)
        let equal = match (start.get(pos - bpp..pos), start.get(pos..pos + bpp)) {
            (Some(prev), Some(cur)) => prev == cur,
            // Truncated buffer: behave as a mismatch and stop.
            _ => break,
        };
        if same != equal {
            if !same {
                // if bpp == 1, then 0 1 1 0 is more efficiently encoded as a
                // single raw block of pixels. For larger bpp, RLE is as good
                // or better.
                if bpp == 1
                    && count + 1 < limit
                    && start.get(pos) != start.get(pos + 1)
                {
                    // C `continue`: the for-loop increment still runs.
                } else {
                    // if RLE can encode the next block better than as a raw
                    // block, back up and leave _all_ the identical pixels for
                    // RLE.
                    count -= 1;
                    break;
                }
            } else {
                break;
            }
        }
        pos += bpp;
        count += 1;
    }

    count
}

/// RLE compress one row, with maximum size `outbuf.len()`.
///
/// Value before repeated bytes is `(count ^ xor_rep) + add_rep`; value before
/// raw bytes is `(count ^ xor_raw) + add_raw`. Returns the number of bytes
/// written or `-1` if the output does not fit (exact C sentinel).
///
/// Port of `ff_rle_encode()`; `inbuf` must hold `w * bpp` bytes.
#[must_use]
pub fn ff_rle_encode(
    outbuf: &mut [u8],
    inbuf: &[u8],
    bpp: i32,
    w: i32,
    add_rep: i32,
    xor_rep: i32,
    add_raw: i32,
    xor_raw: i32,
) -> i32 {
    if w <= 0 {
        // C: the `for (x = 0; x < w; ...)` loop body never runs.
        return 0;
    }
    if bpp <= 0 {
        return -1;
    }
    let bpp = bpp as usize;
    let out_size = outbuf.len();
    let mut out = 0usize;
    let mut ptr = 0usize;
    let mut x: i32 = 0;

    while x < w {
        let rest = inbuf.get(ptr..).unwrap_or(&[]);
        // see if we can encode the next set of pixels with RLE
        let mut count = ff_rle_count_pixels(rest, w - x, bpp as i32, true);
        if count > 1 {
            if out + bpp + 1 > out_size {
                return -1;
            }
            outbuf[out] = ((count ^ xor_rep) + add_rep) as u8;
            out += 1;
            let Some(px) = inbuf.get(ptr..ptr + bpp) else {
                return -1;
            };
            outbuf[out..out + bpp].copy_from_slice(px);
            out += bpp;
        } else {
            // fall back on uncompressed
            count = ff_rle_count_pixels(rest, w - x, bpp as i32, false);
            if count <= 0 {
                // Unreachable for well-formed input; avoid an endless loop.
                return -1;
            }
            let n = bpp * count as usize;
            if out + n >= out_size {
                return -1;
            }
            outbuf[out] = ((count ^ xor_raw) + add_raw) as u8;
            out += 1;
            let Some(px) = inbuf.get(ptr..ptr + n) else {
                return -1;
            };
            outbuf[out..out + n].copy_from_slice(px);
            out += n;
        }

        ptr += count as usize * bpp;
        x += count;
    }

    out as i32
}
