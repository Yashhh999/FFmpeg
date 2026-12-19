//! `ff_reverse` - port of `libavutil/reverse.c`, which `libavcodec/reverse.c`
//! consists of.
//!
//! The table maps every byte to its bit-reversed value; codecs that read
//! little-endian VLC bitstreams (v410, targa, ...) index it to flip codes.

/// Bit-reversed byte: `ff_reverse[i] = reverse_bits8(i)`.
pub const FF_REVERSE: [u8; 256] = build_reverse();

const fn build_reverse() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = (i as u8).reverse_bits();
        i += 1;
    }
    t
}
