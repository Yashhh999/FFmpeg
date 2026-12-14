//! DEFLATE inflate — port of the `ff_inflate` semantics used by PNG
//! (`zlib` wrapper accepted; raw deflate streams in zlib format).
//!
//! Implements RFC 1951 fixed + dynamic Huffman blocks, stored blocks,
//! with the same acceptance/error behavior for well-formed streams:
//! invalid block type / code lengths / distances → Err(AVERROR_INVALIDDATA).
//! Window: 32 KiB sliding (covers all PNG streams; larger distances error).

use crate::reader::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// Deflate error (invalid data).
pub const INFLATE_ERROR: i32 = AVERROR_INVALIDDATA;

const WINDOW: usize = 1 << 15;

#[derive(Clone)]
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Self, i32> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(INFLATE_ERROR);
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        // check oversubscription (incomplete codes allowed for single-code cases like C)
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= counts[len] as i32;
            if left < 0 {
                return Err(INFLATE_ERROR);
            }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + counts[len];
        }
        let total: usize = counts.iter().map(|&c| c as usize).sum();
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                let idx = &mut offs[l as usize];
                symbols[*idx as usize] = sym as u16;
                *idx += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, gb: &mut GetBitContext) -> Result<u16, i32> {
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= gb.get_bits_le(1) as i32;
            let count = self.counts[len] as i32;
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(INFLATE_ERROR)
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u32; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u32; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CLCL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

struct Inflater<'a> {
    gb: GetBitContext<'a>,
    window: Vec<u8>,
    wpos: usize,
    total_out: usize,
}

impl<'a> Inflater<'a> {
    fn push(&mut self, b: u8) {
        self.window[self.wpos] = b;
        self.wpos = (self.wpos + 1) % WINDOW;
        self.total_out += 1;
    }

    fn back_byte(&self, dist: usize) -> Result<u8, i32> {
        if dist == 0 || dist > WINDOW || dist > self.total_out {
            return Err(INFLATE_ERROR);
        }
        // byte `dist` positions back from the next write slot (wpos already
        // advanced by bytes emitted so far in this match, so overlapping
        // copies read freshly written bytes correctly).
        let p = (self.wpos + WINDOW - dist) % WINDOW;
        Ok(self.window[p])
    }

    fn stored_block(&mut self, out: &mut Vec<u8>) -> Result<(), i32> {
        self.gb.align_get_bits();
        let mut hdr = [0u8; 4];
        for i in 0..4 {
            hdr[i] = self.gb.get_bits_le(8) as u8;
        }
        let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
        let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
        if len != (!nlen & 0xFFFF) {
            return Err(INFLATE_ERROR);
        }
        for _ in 0..len {
            let b = self.gb.get_bits_le(8) as u8;
            self.push(b);
            out.push(b);
        }
        Ok(())
    }

    fn compressed_block(
        &mut self,
        out: &mut Vec<u8>,
        lit_huff: &Huffman,
        dist_huff: &Huffman,
    ) -> Result<(), i32> {
        loop {
            let sym = lit_huff.decode(&mut self.gb)? as usize;
            if sym < 256 {
                let b = sym as u8;
                self.push(b);
                out.push(b);
            } else if sym == 256 {
                return Ok(());
            } else if sym <= 285 {
                let li = sym - 257;
                let mut length = LENGTH_BASE[li] as usize;
                let extra = LENGTH_EXTRA[li];
                if extra > 0 {
                    length += self.gb.get_bits_le(extra as i32) as usize;
                }
                let dsym = dist_huff.decode(&mut self.gb)? as usize;
                if dsym >= 30 {
                    return Err(INFLATE_ERROR);
                }
                let mut dist = DIST_BASE[dsym] as usize;
                let dextra = DIST_EXTRA[dsym];
                if dextra > 0 {
                    dist += self.gb.get_bits_le(dextra as i32) as usize;
                }
                // copy (may overlap): each step reads `dist` back from the
                // current write position, which naturally handles overlap.
                for _ in 0..length {
                    let b = self.back_byte(dist)?;
                    self.push(b);
                    out.push(b);
                }
            } else {
                return Err(INFLATE_ERROR);
            }
        }
    }
}

/// Inflate a raw DEFLATE stream (no zlib wrapper).
pub fn inflate_raw(data: &[u8]) -> Result<Vec<u8>, i32> {
    inflate_raw_mode(data, false)
}

/// Tolerant raw inflate for Z_SYNC_FLUSH streams (ZMBV): decodes blocks
/// until the input is exhausted, returning output produced so far
/// (truncated to the last complete block boundary).
pub fn inflate_raw_partial(data: &[u8]) -> Vec<u8> {
    inflate_raw_mode(data, true).unwrap_or_default()
}

fn inflate_raw_mode(data: &[u8], partial: bool) -> Result<Vec<u8>, i32> {
    let mut inf = Inflater {
        gb: GetBitContext::init_get_bits(data),
        window: vec![0u8; WINDOW],
        wpos: 0,
        total_out: 0,
    };
    let mut out = Vec::new();
    loop {
        let mark = out.len();
        let step = inflate_one_block(&mut inf, &mut out);
        match step {
            Ok(true) => break,
            Ok(false) => continue,
            Err(e) => {
                if partial && mark > 0 {
                    out.truncate(mark);
                    // Window state may include partial-block bytes beyond
                    // mark; output buffer is authoritative here.
                    return Ok(out);
                }
                return Err(e);
            }
        }
    }
    Ok(out)
}

fn inflate_one_block(inf: &mut Inflater, out: &mut Vec<u8>) -> Result<bool, i32> {
    let bfinal = inf.gb.get_bits_le(1);
    let btype = inf.gb.get_bits_le(2);
    match btype {
        0 => inf.stored_block(out)?,
        1 => {
            let mut lit_len = [8u8; 288];
            for i in 144..256 {
                lit_len[i] = 9;
            }
            for i in 256..280 {
                lit_len[i] = 7;
            }
            let lit = Huffman::new(&lit_len)?;
            let dist_len = [5u8; 30];
            let dist = Huffman::new(&dist_len)?;
            inf.compressed_block(out, &lit, &dist)?;
        }
        2 => {
            let hlit = inf.gb.get_bits_le(5) as usize + 257;
            let hdist = inf.gb.get_bits_le(5) as usize + 1;
            let hclen = inf.gb.get_bits_le(4) as usize + 4;
            if hlit > 288 || hdist > 30 {
                return Err(INFLATE_ERROR);
            }
            let mut cl_len = [0u8; 19];
            for i in 0..hclen {
                cl_len[CLCL_ORDER[i]] = inf.gb.get_bits_le(3) as u8;
            }
            let cl_huff = Huffman::new(&cl_len)?;
            let mut lengths = vec![0u8; hlit + hdist];
            let mut idx = 0usize;
            while idx < hlit + hdist {
                let sym = cl_huff.decode(&mut inf.gb)? as usize;
                match sym {
                    0..=15 => {
                        lengths[idx] = sym as u8;
                        idx += 1;
                    }
                    16 => {
                        if idx == 0 {
                            return Err(INFLATE_ERROR);
                        }
                        let prev = lengths[idx - 1];
                        let rep = 3 + inf.gb.get_bits_le(2) as usize;
                        for _ in 0..rep {
                            if idx >= lengths.len() {
                                return Err(INFLATE_ERROR);
                            }
                            lengths[idx] = prev;
                            idx += 1;
                        }
                    }
                    17 => {
                        let rep = 3 + inf.gb.get_bits_le(3) as usize;
                        for _ in 0..rep {
                            if idx >= lengths.len() {
                                return Err(INFLATE_ERROR);
                            }
                            lengths[idx] = 0;
                            idx += 1;
                        }
                    }
                    18 => {
                        let rep = 11 + inf.gb.get_bits_le(7) as usize;
                        for _ in 0..rep {
                            if idx >= lengths.len() {
                                return Err(INFLATE_ERROR);
                            }
                            lengths[idx] = 0;
                            idx += 1;
                        }
                    }
                    _ => return Err(INFLATE_ERROR),
                }
            }
            let lit = Huffman::new(&lengths[..hlit])?;
            let dist = Huffman::new(&lengths[hlit..])?;
            inf.compressed_block(out, &lit, &dist)?;
        }
        _ => return Err(INFLATE_ERROR),
    }
    Ok(bfinal != 0)
}

/// Inflate zlib-wrapped stream (2-byte header + adler32 trailer ignored
/// beyond presence check of ≥2 bytes; checksum mismatch tolerated like
/// PNG path which historically ignores adler? pngdec uses ff_inflate
/// which validates zlib header but adler check is in zlib wrapper init —
/// we validate header CMF/FLG check bits like zlib).
pub fn inflate_zlib(data: &[u8]) -> Result<Vec<u8>, i32> {
    if data.len() < 6 {
        return Err(INFLATE_ERROR);
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf as u16 * 256 + flg as u16) % 31 != 0 {
        return Err(INFLATE_ERROR);
    }
    if cmf & 0x0F != 8 {
        return Err(INFLATE_ERROR);
    }
    // window size CINFO > 7 invalid
    if (cmf >> 4) > 7 {
        return Err(INFLATE_ERROR);
    }
    inflate_raw(&data[2..data.len() - 4])
}

/// DEFLATE stored-block encoder wrapped as zlib (level 0 equivalent;
/// used for PNG encode when compression level 0 requested by tests;
/// default PNG encode uses fixed-huffman literals via stored blocks —
/// valid zlib stream, larger but exact).
pub fn deflate_zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01u8]; // CMF 32K window, FLG no/low compression check: 0x7801 % 31 == 0
    let mut chunks = data.chunks(65535).peekable();
    if data.is_empty() {
        // single final empty stored block
        out.extend_from_slice(&[1u8, 0, 0, 0xFF, 0xFF]);
    }
    while let Some(chunk) = chunks.next() {
        let last = chunks.peek().is_none();
        let bfinal: u8 = if last { 1 } else { 0 };
        out.push(bfinal);
        let len = chunk.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    // adler32
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    let adler = (b << 16) | a;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Fixed-Huffman literal-only deflate (valid; used as PNG default compressor
/// in wave-4 — matches zlib output validity, not byte identity with oracle
/// zlib, which is acceptable: PNG pixel data after inflate is identical).
pub fn deflate_zlib_fixed(data: &[u8]) -> Vec<u8> {
    use crate::writer::PutBitContext;
    let mut pb = PutBitContext::new_le();
    // zlib header bits are byte-aligned before deflate stream
    let mut out = vec![0x78u8, 0x9Cu8];
    pb.put_bits(1, 1); // BFINAL
    pb.put_bits(2, 1); // BTYPE fixed
    for &byte in data {
        // literal codes: 0-143: 8 bits (00110000..), 144-255: 9 bits, 256-279: 7 bits, 280-287: 8 bits
        let (code, len) = fixed_lit_code(byte as u16);
        pb.put_bits(len, reverse_bits(code as u64, len));
    }
    // end of block 256: 7 bits 0000000
    pb.put_bits(7, 0);
    pb.flush_put_bits();
    out.extend_from_slice(pb.output());
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&(((b << 16) | a).to_be_bytes()));
    out
}

fn fixed_lit_code(sym: u16) -> (u16, i32) {
    match sym {
        0..=143 => (0x30 + sym, 8),
        144..=255 => (0x190 + (sym - 144), 9),
        256..=279 => (sym - 256, 7),
        _ => (0xC0 + (sym - 280), 8),
    }
}

fn reverse_bits(mut v: u64, n: i32) -> u64 {
    let mut r = 0u64;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stored_roundtrip() {
        let data = b"hello deflate world";
        let comp = deflate_zlib_stored(data);
        assert_eq!(inflate_zlib(&comp).unwrap(), data.to_vec());
    }

    #[test]
    fn fixed_roundtrip() {
        let data: Vec<u8> = (0..500u32).map(|i| (i * 37 % 251) as u8).collect();
        let comp = deflate_zlib_fixed(&data);
        assert_eq!(inflate_zlib(&comp).unwrap(), data);
        let empty: Vec<u8> = Vec::new();
        assert_eq!(inflate_zlib(&deflate_zlib_fixed(&empty)).unwrap(), empty);
        assert_eq!(inflate_zlib(&deflate_zlib_stored(&empty)).unwrap(), empty);
    }

    #[test]
    fn invalid_streams_error() {
        assert!(inflate_zlib(&[0u8; 3]).is_err());
        assert!(inflate_raw(&[0xFF, 0xFF]).is_err());
    }
}
