//! Bounded DEFLATE inflate.
//!
//! `rustmpeg_bitstream::inflate` is one-shot and has no output limit: a
//! truncated stream makes the checked bit reader zero-fill forever, and a
//! Huffman block can then keep emitting literals without consuming input.
//! Codecs in this crate feed untrusted, possibly truncated packets to the
//! inflater, so this module re-implements the same inflate algorithm with an
//! explicit output cap (mirroring zlib's `avail_out` limit in the C codecs)
//! and a no-progress guard. Valid streams decode exactly like the shared
//! implementation.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_util::error::AVERROR_INVALIDDATA;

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
                return Err(AVERROR_INVALIDDATA);
            }
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut left: i32 = 1;
        for len in 1..16 {
            left <<= 1;
            left -= i32::from(counts[len]);
            if left < 0 {
                return Err(AVERROR_INVALIDDATA);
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
            let count = i32::from(self.counts[len]);
            if code - first < count {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(AVERROR_INVALIDDATA)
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
    max_out: usize,
}

impl<'a> Inflater<'a> {
    fn new(data: &'a [u8], max_out: usize) -> Self {
        Self {
            gb: GetBitContext::init_get_bits(data),
            window: vec![0u8; WINDOW],
            wpos: 0,
            total_out: 0,
            max_out,
        }
    }

    fn push(&mut self, b: u8) -> Result<(), i32> {
        if self.total_out >= self.max_out {
            return Err(AVERROR_INVALIDDATA);
        }
        self.window[self.wpos] = b;
        self.wpos = (self.wpos + 1) % WINDOW;
        self.total_out += 1;
        Ok(())
    }

    fn back_byte(&self, dist: usize) -> Result<u8, i32> {
        if dist == 0 || dist > WINDOW || dist > self.total_out {
            return Err(AVERROR_INVALIDDATA);
        }
        let p = (self.wpos + WINDOW - dist) % WINDOW;
        Ok(self.window[p])
    }

    fn stored_block(&mut self, out: &mut Vec<u8>) -> Result<(), i32> {
        self.gb.align_get_bits();
        let mut hdr = [0u8; 4];
        for h in &mut hdr {
            *h = self.gb.get_bits_le(8) as u8;
        }
        let len = u16::from_le_bytes([hdr[0], hdr[1]]) as usize;
        let nlen = u16::from_le_bytes([hdr[2], hdr[3]]) as usize;
        if len != (!nlen & 0xFFFF) {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.total_out.saturating_add(len) > self.max_out {
            return Err(AVERROR_INVALIDDATA);
        }
        for _ in 0..len {
            let b = self.gb.get_bits_le(8) as u8;
            self.push(b)?;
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
                self.push(b)?;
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
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut dist = DIST_BASE[dsym] as usize;
                let dextra = DIST_EXTRA[dsym];
                if dextra > 0 {
                    dist += self.gb.get_bits_le(dextra as i32) as usize;
                }
                for _ in 0..length {
                    let b = self.back_byte(dist)?;
                    self.push(b)?;
                    out.push(b);
                }
            } else {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    }

    /// Decode one block; `Ok(true)` on the final block.
    fn one_block(&mut self, out: &mut Vec<u8>) -> Result<bool, i32> {
        let bfinal = self.gb.get_bits_le(1);
        let btype = self.gb.get_bits_le(2);
        match btype {
            0 => self.stored_block(out)?,
            1 => {
                let mut lit_len = [8u8; 288];
                for l in lit_len.iter_mut().take(256).skip(144) {
                    *l = 9;
                }
                for l in lit_len.iter_mut().take(280).skip(256) {
                    *l = 7;
                }
                let lit = Huffman::new(&lit_len)?;
                let dist_len = [5u8; 30];
                let dist = Huffman::new(&dist_len)?;
                self.compressed_block(out, &lit, &dist)?;
            }
            2 => {
                let hlit = self.gb.get_bits_le(5) as usize + 257;
                let hdist = self.gb.get_bits_le(5) as usize + 1;
                let hclen = self.gb.get_bits_le(4) as usize + 4;
                if hlit > 288 || hdist > 30 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut cl_len = [0u8; 19];
                for i in 0..hclen {
                    cl_len[CLCL_ORDER[i]] = self.gb.get_bits_le(3) as u8;
                }
                let cl_huff = Huffman::new(&cl_len)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut idx = 0usize;
                while idx < hlit + hdist {
                    let sym = cl_huff.decode(&mut self.gb)? as usize;
                    match sym {
                        0..=15 => {
                            lengths[idx] = sym as u8;
                            idx += 1;
                        }
                        16 => {
                            if idx == 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            let prev = lengths[idx - 1];
                            let rep = 3 + self.gb.get_bits_le(2) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                lengths[idx] = prev;
                                idx += 1;
                            }
                        }
                        17 => {
                            let rep = 3 + self.gb.get_bits_le(3) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                lengths[idx] = 0;
                                idx += 1;
                            }
                        }
                        18 => {
                            let rep = 11 + self.gb.get_bits_le(7) as usize;
                            for _ in 0..rep {
                                if idx >= lengths.len() {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                lengths[idx] = 0;
                                idx += 1;
                            }
                        }
                        _ => return Err(AVERROR_INVALIDDATA),
                    }
                }
                let lit = Huffman::new(&lengths[..hlit])?;
                let dist = Huffman::new(&lengths[hlit..])?;
                self.compressed_block(out, &lit, &dist)?;
            }
            _ => return Err(AVERROR_INVALIDDATA),
        }
        Ok(bfinal != 0)
    }
}

/// zlib-wrapped inflate requiring a complete stream (upstream `inflate(...,
/// Z_FINISH) == Z_STREAM_END`), with the output capped at `max_out` bytes.
pub fn inflate_zlib_bounded(data: &[u8], max_out: usize) -> Result<Vec<u8>, i32> {
    if data.len() < 6 {
        return Err(AVERROR_INVALIDDATA);
    }
    let (cmf, flg) = (data[0], data[1]);
    if (u16::from(cmf) * 256 + u16::from(flg)) % 31 != 0 || cmf & 0x0F != 8 || (cmf >> 4) > 7 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut inf = Inflater::new(&data[2..data.len() - 4], max_out);
    let mut out = Vec::new();
    loop {
        if inf.one_block(&mut out)? {
            return Ok(out);
        }
    }
}

/// Raw-deflate inflate tolerating truncation: complete blocks decoded before
/// an error are returned (Z_SYNC_FLUSH style), always terminating thanks to
/// `max_out`.
pub fn inflate_raw_partial_bounded(data: &[u8], max_out: usize) -> Vec<u8> {
    let mut inf = Inflater::new(data, max_out);
    let mut out = Vec::new();
    loop {
        let mark = out.len();
        match inf.one_block(&mut out) {
            Ok(true) => return out,
            Ok(false) => continue,
            Err(_) => {
                out.truncate(mark);
                return out;
            }
        }
    }
}
