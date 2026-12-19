//! Start-code candidate scanner - literal port of `libavcodec/startcode.c`
//! (FFmpeg release/9.1).
//!
//! `ff_startcode_find_candidate_c()` returns the index of the first zero byte
//! in `buf[..size]` (or `size` when none). The fast path reads 8 (or 4) bytes
//! at a time with native-endian unaligned loads; C relies on
//! `AV_INPUT_BUFFER_PADDING_SIZE` zero padding past `size`, which this safe
//! port models by reading missing bytes as zero, so any slice length works
//! without panicking.

/// `ff_startcode_find_candidate_c()`.
pub fn ff_startcode_find_candidate_c(buf: &[u8]) -> i32 {
    let size = buf.len() as i32;
    let mut i: i32 = 0;

    #[cfg(target_pointer_width = "64")]
    {
        // HAVE_FAST_UNALIGNED && HAVE_FAST_64BIT
        while i < size {
            let mut w = [0u8; 8];
            for (k, b) in w.iter_mut().enumerate() {
                *b = buf.get(i as usize + k).copied().unwrap_or(0);
            }
            let x = u64::from_ne_bytes(w);
            if (!x & x.wrapping_sub(0x0101_0101_0101_0101)) & 0x8080_8080_8080_8080 != 0 {
                break;
            }
            i += 8;
        }
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        // HAVE_FAST_UNALIGNED, 32-bit word
        while i < size {
            let mut w = [0u8; 4];
            for (k, b) in w.iter_mut().enumerate() {
                *b = buf.get(i as usize + k).copied().unwrap_or(0);
            }
            let x = u32::from_ne_bytes(w);
            if (!x & x.wrapping_sub(0x0101_0101)) & 0x8080_8080 != 0 {
                break;
            }
            i += 4;
        }
    }

    while i < size {
        if buf[i as usize] == 0 {
            break;
        }
        i += 1;
    }
    i
}
