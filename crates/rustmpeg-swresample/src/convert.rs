//! Per-sample format conversion â€” literal port of the `CONV_FUNC` matrix in
//! `libswresample/audioconvert.c` (upstream @ 6f15ff6).
//!
//! Integer paths use C's truncating shifts/multiplies (`wrapping` where C
//! would overflow in practice; values are in-range by construction).
//! Float paths use `lrintf`/`llrint` equivalents: round-to-nearest-even
//! (`f32::round_ties_even`) then saturating clip (`av_clipl_*`), exactly as
//! `av_clip_int16(lrintf(...))` etc. compose in C.

use rustmpeg_util::{av_clip_int16, av_clip_int8, av_clip_uint8, AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_U8};

#[inline]
fn clipl_i32(v: i64) -> i32 {
    if v > i32::MAX as i64 { i32::MAX } else if v < i32::MIN as i64 { i32::MIN } else { v as i32 }
}

/// Convert one packed sample value. `src`/`dst` are packed formats
/// (planar handled by caller via stride extraction, like C's conv_f).
/// Returns the raw output bytes written into `dst` (little-endian native
/// layout, matching C memory layout on LE hosts; BE hosts go through the
/// same byte order as the C code's typed stores â€” tests run LE).
pub fn convert_sample(dst_fmt: i32, src_fmt: i32, src: &[u8], dst: &mut [u8]) {
    // Read source as f64-normalized generic via format-specific decode,
    // then encode. To stay bit-exact with C's integer shortcuts, the
    // integer->integer paths use the C expressions directly.
    match (src_fmt, dst_fmt) {
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_U8) => dst[0] = src[0],
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16) => {
            let v = ((src[0] as i32 - 0x80) << 8) as i16;
            dst[..2].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S32) => {
            let v = ((src[0] as i32 - 0x80) << 24) as i32;
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S64) => {
            let v = ((src[0] as i64 - 0x80) << 56) as i64;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_FLT) => {
            let v = (src[0] as i32 - 0x80) as f32 * (1.0f32 / 128.0);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_DBL) => {
            let v = (src[0] as i32 - 0x80) as f64 * (1.0 / 128.0);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8) => {
            let v = i16::from_le_bytes([src[0], src[1]]);
            dst[0] = ((v >> 8) as i32 + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16) => dst[..2].copy_from_slice(&src[..2]),
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32) => {
            let v = i16::from_le_bytes([src[0], src[1]]) as i32 * (1 << 16);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S64) => {
            let v = (i16::from_le_bytes([src[0], src[1]]) as i64) << 48;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT) => {
            let v = i16::from_le_bytes([src[0], src[1]]) as f32 * (1.0f32 / 32768.0);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DBL) => {
            let v = i16::from_le_bytes([src[0], src[1]]) as f64 * (1.0 / 32768.0);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_U8) => {
            let v = i32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            dst[0] = ((v >> 24) as i32 + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S16) => {
            let v = i32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            dst[..2].copy_from_slice(&((v >> 16) as i16).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S32) => dst[..4].copy_from_slice(&src[..4]),
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S64) => {
            let v = (i32::from_le_bytes([src[0], src[1], src[2], src[3]]) as i64) << 32;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_FLT) => {
            let v = i32::from_le_bytes([src[0], src[1], src[2], src[3]]) as f32 * (1.0f32 / 2147483648.0f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_DBL) => {
            let v = i32::from_le_bytes([src[0], src[1], src[2], src[3]]) as f64 * (1.0 / 2147483648.0);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_U8) => {
            let v = i64::from_le_bytes(src[..8].try_into().unwrap());
            dst[0] = ((v >> 56) as i32 + 0x80) as u8;
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S16) => {
            let v = i64::from_le_bytes(src[..8].try_into().unwrap());
            dst[..2].copy_from_slice(&((v >> 48) as i16).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S32) => {
            let v = i64::from_le_bytes(src[..8].try_into().unwrap());
            dst[..4].copy_from_slice(&((v >> 32) as i32).to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_S64) => dst[..8].copy_from_slice(&src[..8]),
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_FLT) => {
            let v = i64::from_le_bytes(src[..8].try_into().unwrap()) as f32 * (1.0f32 / 9223372036854775808.0f32);
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_S64, AV_SAMPLE_FMT_DBL) => {
            let v = i64::from_le_bytes(src[..8].try_into().unwrap()) as f64 * (1.0 / 9223372036854775808.0);
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_U8) => {
            let v = f32::from_le_bytes(src[..4].try_into().unwrap());
            dst[0] = av_clip_uint8(lrintf(v * 128.0) + 0x80);
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16) => {
            let v = f32::from_le_bytes(src[..4].try_into().unwrap());
            dst[..2].copy_from_slice(&av_clip_int16(lrintf(v * 32768.0)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S32) => {
            let v = f32::from_le_bytes(src[..4].try_into().unwrap());
            dst[..4].copy_from_slice(&clipl_i32(llrintf(v * 2147483648.0f32)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S64) => {
            let v = f32::from_le_bytes(src[..4].try_into().unwrap());
            dst[..8].copy_from_slice(&llrintf(v * 9223372036854775808.0f32).to_le_bytes());
        }
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_FLT) => dst[..4].copy_from_slice(&src[..4]),
        (AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DBL) => {
            let v = f32::from_le_bytes(src[..4].try_into().unwrap()) as f64;
            dst[..8].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_U8) => {
            let v = f64::from_le_bytes(src[..8].try_into().unwrap());
            dst[0] = av_clip_uint8(lrint(v * 128.0) + 0x80);
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S16) => {
            let v = f64::from_le_bytes(src[..8].try_into().unwrap());
            dst[..2].copy_from_slice(&av_clip_int16(lrint(v * 32768.0)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S32) => {
            let v = f64::from_le_bytes(src[..8].try_into().unwrap());
            dst[..4].copy_from_slice(&clipl_i32(llrint(v * 2147483648.0)).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_S64) => {
            let v = f64::from_le_bytes(src[..8].try_into().unwrap());
            dst[..8].copy_from_slice(&llrint(v * 9223372036854775808.0).to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_FLT) => {
            let v = f64::from_le_bytes(src[..8].try_into().unwrap()) as f32;
            dst[..4].copy_from_slice(&v.to_le_bytes());
        }
        (AV_SAMPLE_FMT_DBL, AV_SAMPLE_FMT_DBL) => dst[..8].copy_from_slice(&src[..8]),
        (AV_SAMPLE_FMT_DSD, AV_SAMPLE_FMT_DSD) => dst[0] = src[0],
        _ => {
            // Unsupported pair (e.g. DSD->non-FLT has no C converter; pairs
            // with DSD involve the dsd2pcm filter state). Zero-fill to keep
            // the safe layer total; swresample context rejects these earlier.
            dst.fill(0);
        }
    }
}

/// `lrintf`: round half-to-even to i32 (C default rounding mode).
/// Out-of-range/NaN follow C's UB-free clip composition: Rust saturates.
#[inline]
pub fn lrintf(v: f32) -> i32 {
    let r = v.round_ties_even();
    if r >= i32::MAX as f32 { i32::MAX } else if r <= i32::MIN as f32 { i32::MIN } else { r as i32 }
}

/// `llrintf` â†’ i64.
#[inline]
pub fn llrintf(v: f32) -> i64 {
    let r = v.round_ties_even();
    if r >= i64::MAX as f32 { i64::MAX } else if r <= i64::MIN as f32 { i64::MIN } else { r as i64 }
}

/// `lrint` (double arg) â†’ i32.
#[inline]
pub fn lrint(v: f64) -> i32 {
    let r = v.round_ties_even();
    if r >= i32::MAX as f64 { i32::MAX } else if r <= i32::MIN as f64 { i32::MIN } else { r as i32 }
}

/// `llrint` (double arg) â†’ i64.
#[inline]
pub fn llrint(v: f64) -> i64 {
    let r = v.round_ties_even();
    if r >= i64::MAX as f64 { i64::MAX } else if r <= i64::MIN as f64 { i64::MIN } else { r as i64 }
}

/// Silence fill byte for a format (audioconvert.c `ctx->silence` init):
/// U8/U8P â†’ 0x80, DSD â†’ 0x69, else 0x00. (Packed fmt input here.)
pub fn silence_byte(packed_fmt: i32) -> u8 {
    match packed_fmt {
        AV_SAMPLE_FMT_U8 => 0x80,
        AV_SAMPLE_FMT_DSD => 0x69,
        _ => 0x00,
    }
}

/// Whether the C converter table has a (packed) pair. Mirrors
/// `fmt_pair_to_conv_functions` non-NULL entries (DSD->FLT needs filter
/// state and is excluded here; only identity DSD->DSD is direct).
pub fn pair_supported(out_fmt_packed: i32, in_fmt_packed: i32) -> bool {
    // DSD source only converts to FLT (via filter) or DSD identity in C.
    if in_fmt_packed == AV_SAMPLE_FMT_DSD {
        return out_fmt_packed == AV_SAMPLE_FMT_DSD || out_fmt_packed == AV_SAMPLE_FMT_FLT;
    }
    // All other 6x6 packed combos exist in the C table.
    matches!(
        (in_fmt_packed, out_fmt_packed),
        (0..=4 | 10, 0..=4 | 10)
    )
}

/// Convert a strided packed buffer: src stride `is`, dst stride `os`,
/// `nb_samples` samples. Mirrors one `conv_f` call.
pub fn convert_buffer(
    dst_fmt: i32,
    src_fmt: i32,
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    nb_samples: usize,
) {
    for i in 0..nb_samples {
        let s = &src[i * src_stride..(i + 1) * src_stride];
        let d0 = i * dst_stride;
        let d = &mut dst[d0..d0 + dst_stride];
        convert_sample(dst_fmt, src_fmt, s, d);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustmpeg_util::*;

    fn packed(fmt: i32, v: &[u8]) -> (Vec<u8>, i32) {
        (v.to_vec(), fmt)
    }

    #[test]
    fn integer_shifts_exact() {
        let mut d = [0u8; 8];
        // U8 255 -> S16: (255-128)<<8 = 32512
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, &[255], &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 32512);
        // U8 0 -> S16: (-128)<<8 = -32768
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_U8, &[0], &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), -32768);
        // S16 0x7FFF -> U8: (0x7FFF>>8)+0x80 = 0x7F+0x80 = 255
        convert_sample(AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_S16, &0x7FFFi16.to_le_bytes(), &mut d);
        assert_eq!(d[0], 255);
        // S32 -1 -> S16: >>16 = -1
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S32, &(-1i32).to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), -1);
        // S16 max -> S32: 32767<<16
        convert_sample(AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_S16, &32767i16.to_le_bytes(), &mut d);
        assert_eq!(i32::from_le_bytes(d[..4].try_into().unwrap()), 32767 << 16);
        // S64 min -> FLT: -2^63 * 1/2^63 = -1.0
        convert_sample(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S64, &i64::MIN.to_le_bytes(), &mut d);
        assert_eq!(f32::from_le_bytes(d[..4].try_into().unwrap()), -1.0f32);
    }

    #[test]
    fn float_rounding_and_clip() {
        let mut d = [0u8; 8];
        // FLT 1.0 -> S16: lrintf(32768) clipped to 32767
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT, &1.0f32.to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 32767);
        // FLT 0.5 -> S16: 16384
        convert_sample(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_FLT, &0.5f32.to_le_bytes(), &mut d);
        assert_eq!(i16::from_le_bytes(d[..2].try_into().unwrap()), 16384);
        // FLT -1.0 -> U8: lrintf(-128)+0x80 = 0
        convert_sample(AV_SAMPLE_FMT_U8, AV_SAMPLE_FMT_FLT, &(-1.0f32).to_le_bytes(), &mut d);
        assert_eq!(d[0], 0);
        // ties-to-even: 0.5 * 32768 = 16384 exact; 1.5/32768 -> 1.5 ties to 2? lrintf(1.5)=2
        assert_eq!(lrintf(1.5), 2);
        assert_eq!(lrintf(2.5), 2);
        assert_eq!(lrintf(-2.5), -2);
        // DBL 2.0 -> S32: clamps to INT_MAX via clipl
        convert_sample(AV_SAMPLE_FMT_S32, AV_SAMPLE_FMT_DBL, &2.0f64.to_le_bytes(), &mut d);
        assert_eq!(i32::from_le_bytes(d[..4].try_into().unwrap()), i32::MAX);
        // S16 -> FLT exact: 16384 * 1/32768 = 0.5
        convert_sample(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, &16384i16.to_le_bytes(), &mut d);
        assert_eq!(f32::from_le_bytes(d[..4].try_into().unwrap()), 0.5f32);
        let _ = av_clip_int8(0);
    }

    #[test]
    fn pair_support_and_buffer() {
        assert!(pair_supported(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16));
        assert!(pair_supported(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_S16));
        assert!(pair_supported(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_DSD));
        assert!(!pair_supported(AV_SAMPLE_FMT_S16, AV_SAMPLE_FMT_DSD));
        assert_eq!(silence_byte(AV_SAMPLE_FMT_U8), 0x80);
        assert_eq!(silence_byte(AV_SAMPLE_FMT_FLT), 0x00);
        let src: Vec<u8> = [0i16, 16384i16, -32768i16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut dst = vec![0u8; 12];
        convert_buffer(AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_S16, &src, 2, &mut dst, 4, 3);
        assert_eq!(f32::from_le_bytes(dst[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(dst[4..8].try_into().unwrap()), 0.5);
        assert_eq!(f32::from_le_bytes(dst[8..12].try_into().unwrap()), -1.0);
        let _ = packed(AV_SAMPLE_FMT_S16, &[]);
    }
}
