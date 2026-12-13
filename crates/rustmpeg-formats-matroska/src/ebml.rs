//! EBML variable-length integers (matroskadec `ebml_read_length` /
//! `ebml_read_id` semantics).
//!
//! IDs: leading-bit counted length (1-4 bytes), value bits kept as-is.
//! Sizes: leading-bit counted, value bits masked; all-ones = unknown.

use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// Read an EBML ID (1-4 bytes). Returns (id, bytes_read).
pub fn read_id(data: &[u8], pos: usize) -> Result<(u32, usize), i32> {
    if pos >= data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let first = data[pos];
    if first == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let leading = first.leading_zeros() as usize; // 0..7
    let nlen = leading + 1;
    if nlen > 4 || pos + nlen > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut id: u32 = 0;
    for i in 0..nlen {
        id = (id << 8) | data[pos + i] as u32;
    }
    Ok((id, nlen))
}

/// Read an EBML size (1-8 bytes). Returns (size_or_-1_unknown, bytes_read).
/// Unknown size encoded as all value-bits set.
pub fn read_size(data: &[u8], pos: usize) -> Result<(i64, usize), i32> {
    if pos >= data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let first = data[pos];
    if first == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let leading = first.leading_zeros() as usize;
    let nlen = leading + 1;
    if nlen > 8 || pos + nlen > data.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    // value bits: first byte masked to low (7-leading) bits
    let mask: u64 = if leading >= 7 { 0 } else { (1u64 << (7 - leading)) - 1 };
    let mut val: u64 = (first as u64) & mask;
    for i in 1..nlen {
        val = (val << 8) | data[pos + i] as u64;
    }
    // unknown = all value bits set
    let total_bits = 7 * nlen as u32 - leading as u32;
    let unknown_val = if total_bits >= 64 { u64::MAX } else { (1u64 << total_bits) - 1 };
    if val == unknown_val {
        Ok((-1, nlen))
    } else {
        Ok((val as i64, nlen))
    }
}

/// Encode an EBML ID (u32 with leading marker bit preserved).
pub fn write_id(out: &mut Vec<u8>, id: u32) {
    // determine length from highest set marker: count leading zeros of top byte
    let bytes = id.to_be_bytes();
    // find first nonzero byte
    let mut start = 0;
    while start < 3 && bytes[start] == 0 {
        start += 1;
    }
    out.extend_from_slice(&bytes[start..]);
}

/// Encode a size with the smallest width that fits (like upstream ebml_put_size with width 0 = minimal).
pub fn write_size_min(out: &mut Vec<u8>, size: u64) {
    // widths 1..8: max value fitting = 2^(7*w)-2 (reserve all-ones for unknown)
    for w in 1..=8usize {
        let maxv: u64 = (1u64 << (7 * w as u32)) - 2;
        if size <= maxv {
            write_size_width(out, size, w);
            return;
        }
    }
    write_size_width(out, size, 8);
}

pub fn write_size_width(out: &mut Vec<u8>, size: u64, width: usize) {
    let mut buf = vec![0u8; width];
    // marker bit at position: byte0 bit (7-(width-1))... marker = 1 << (8-width) in first byte's high bits: value = 0x80>>(width-1)
    let marker: u64 = 1u64 << (56 - (width as u32 - 1) * 8 + (8 - width as u32));
    // Simpler: construct big-endian integer of width bytes with marker ORed:
    let mut v: u64 = size;
    // place size bits into low (7*width) bits, set marker bit above them:
    let marker_bit = 7 * width as u32; // bit position of marker in the width*8-bit field counting from LSB=0? 
    // total field bits = width*8; value bits = 7*width; marker at bit (7*width) from LSB side of field.
    v |= 1u64 << marker_bit;
    // store low `width` bytes big-endian (v fits in width bytes since marker at 7w <= 8w-1)
    for i in (0..width).rev() {
        buf[i] = (v & 0xFF) as u8;
        v >>= 8;
    }
    out.extend_from_slice(&buf);
}

/// Signed vint (block header lace counts use unsigned; not needed wave-5).
pub fn write_uint(out: &mut Vec<u8>, v: u64, width: usize) {
    for i in (0..width).rev() {
        out.push(((v >> (8 * i)) & 0xFF) as u8);
    }
}

/// Read big-endian unsigned of `n` bytes.
pub fn read_uint(data: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in data {
        v = (v << 8) | b as u64;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn id_and_size_roundtrip() {
        // EBML header id 0x1A45DFA3
        let (id, n) = read_id(&[0x1A, 0x45, 0xDF, 0xA3], 0).unwrap();
        assert_eq!((id, n), (0x1A45DFA3, 4));
        // segment 0x18538067
        let (id, _) = read_id(&[0x18, 0x53, 0x80, 0x67], 0).unwrap();
        assert_eq!(id, 0x18538067);
        // 1-byte id 0xEC (Void), 0xBF CRC
        assert_eq!(read_id(&[0xEC], 0).unwrap().0, 0xEC);
        // sizes: 0x80 = 0 width1, 0xFF = unknown width1, 0x7FFF? width2: 01 00 = 256
        assert_eq!(read_size(&[0x80], 0).unwrap(), (0, 1));
        assert_eq!(read_size(&[0xFF], 0).unwrap(), (-1, 1));
        assert_eq!(read_size(&[0xFE], 0).unwrap(), (126, 1));
        assert_eq!(read_size(&[0x40, 0x00], 0).unwrap(), (0, 2));
        assert_eq!(read_size(&[0x40, 0x05], 0).unwrap(), (5, 2));
        // write/read roundtrips
        for v in [0u64, 1, 126, 127, 300, 16382, 100000] {
            let mut buf = Vec::new();
            write_size_min(&mut buf, v);
            let (back, n) = read_size(&buf, 0).unwrap();
            assert_eq!(back as u64, v, "v={} bytes={:02x?}", v, buf);
            assert_eq!(n, buf.len());
        }
        // unknown 8-byte
        let mut buf = Vec::new();
        write_size_width(&mut buf, (1u64 << 56) - 2, 8);
        // all-ones unknown in 1 byte
        let mut u = Vec::new();
        write_size_width(&mut u, 0x7F, 1);
        assert_eq!(read_size(&u, 0).unwrap().0, -1);
    }
}
