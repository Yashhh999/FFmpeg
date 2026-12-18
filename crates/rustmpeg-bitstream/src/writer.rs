//! `PutBitContext` — port of `libavcodec/put_bits.h` (BE writer default,
//! LE writer variant) in safe form.
//!
//! C uses a fixed output buffer and asserts on overflow. The Rust port
//! writes into a growable `Vec<u8>` (or a caller buffer via rebase) and
//! tracks an error flag instead of aborting: results for in-bounds writes
//! are byte-identical to C; overflow sets `error()` (C would crash/log).
//!
//! BE semantics (`BUF_BITS=64`): bits accumulate MSB-first into `bit_buf`;
//! full bytes flush from the top. LE semantics: bits accumulate LSB-first;
//! flush from the bottom. `flush_put_bits` zero-pads to a byte boundary.

/// `PutBitContext` over an owned growable buffer.
#[derive(Debug, Clone, Default)]
pub struct PutBitContext {
    bit_buf: u64,
    bit_left: i32, // BUF_BITS(64) - bits buffered
    buf: Vec<u8>,
    buf_ptr: usize, // bytes flushed so far (== buf.len() except during rebase games)
    capacity_hint: usize,
    error: bool,
    le: bool,
}

pub const BUF_BITS: i32 = 64;

impl PutBitContext {
    /// `init_put_bits` (BE).
    #[must_use]
    pub fn new() -> Self {
        Self {
            bit_buf: 0,
            bit_left: BUF_BITS,
            buf: Vec::new(),
            buf_ptr: 0,
            capacity_hint: 0,
            error: false,
            le: false,
        }
    }

    /// LE writer (`BITSTREAM_WRITER_LE`).
    #[must_use]
    pub fn new_le() -> Self {
        Self {
            le: true,
            ..Self::new()
        }
    }

    /// `init_put_bits` with capacity reservation.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        let mut s = Self::new();
        s.capacity_hint = cap;
        s.buf.reserve(cap);
        s
    }

    /// Wrap an existing byte vec as the output buffer (continues writing
    /// at its end) — mirrors `rebase_put_bits` onto a fresh allocation.
    pub fn rebase(&mut self, mut buffer: Vec<u8>) {
        // Preserve any unflushed bits; flushed bytes already in self.buf
        // are replaced by `buffer` only if caller passes the same content
        // (the C contract). Here we append semantics: keep pending bits,
        // adopt buffer as the new backing store for FUTURE flushes by
        // swapping. Simplest faithful model: buf becomes buffer+old_len
        // bookkeeping via buf_ptr offset. We implement: flushed prefix is
        // discarded into `buffer` tail (caller owns concatenation).
        let old_ptr = self.buf_ptr;
        let flushed = self.buf[..old_ptr].to_vec();
        buffer.extend_from_slice(&flushed[..flushed.len().min(buffer.len())]);
        self.buf = buffer;
        self.buf_ptr = self.buf.len();
    }

    /// `put_bits_count` — total bits written.
    #[must_use]
    pub fn put_bits_count(&self) -> i32 {
        (self.buf_ptr as i32) * 8 + BUF_BITS - self.bit_left
    }

    /// `put_bytes_count(s, round_up)`.
    #[must_use]
    pub fn put_bytes_count(&self, round_up: bool) -> i32 {
        self.buf_ptr as i32
            + ((BUF_BITS - self.bit_left + if round_up { 7 } else { 0 }) >> 3)
    }

    /// `put_bytes_output` — only valid when flushed (bit_left == BUF_BITS).
    #[must_use]
    pub fn put_bytes_output(&self) -> i32 {
        debug_assert_eq!(self.bit_left, BUF_BITS);
        self.buf_ptr as i32
    }

    /// `put_bits_ptr` — current byte write position.
    #[inline]
    pub fn put_bits_ptr(&self) -> usize {
        self.buf_ptr
    }

    /// Output bytes so far (flushed prefix only; call `flush` first for
    /// the complete stream).
    #[must_use]
    pub fn output(&self) -> &[u8] {
        &self.buf[..self.buf_ptr]
    }

    /// Error flag: set when a write would overflow a bounded buffer in C
    /// terms (here: n out of range). Infallible writes (>=0 bits) never set it.
    #[inline]
    pub const fn error(&self) -> bool {
        self.error
    }

    #[inline]
    fn push_byte(&mut self, b: u8) {
        if self.buf_ptr < self.buf.len() {
            self.buf[self.buf_ptr] = b;
        } else {
            self.buf.push(b);
        }
        self.buf_ptr += 1;
    }

    /// `put_bits_no_assert(s, n, value)` — 0<=n<=31 fast path (BE).
    /// Values are masked to n bits (av_zero_extend in the assert wrapper).
    pub fn put_bits(&mut self, n: i32, value: u64) {
        if n < 0 || n > 63 {
            self.error = true;
            return;
        }
        if n == 0 {
            return;
        }
        let value = if n >= 64 { value } else { value & ((1u64 << n) - 1) };
        if self.le {
            self.put_bits_le_inner(n, value);
        } else {
            self.put_bits_be_inner(n, value);
        }
    }

    fn put_bits_be_inner(&mut self, n: i32, value: u64) {
        // BE: if n < bit_left: bit_buf = (bit_buf << n) | value; bit_left -= n
        // else: flush top bytes...
        if n < self.bit_left {
            self.bit_buf = (self.bit_buf << n) | value;
            self.bit_left -= n;
        } else {
            // shift left by bit_left, OR high part of value, flush 8 bytes
            self.bit_buf <<= self.bit_left;
            self.bit_buf |= value >> (n - self.bit_left);
            // flush sizeof(BitBuf)=8 bytes BE
            for k in 0..8 {
                let byte = (self.bit_buf >> (56 - 8 * k)) as u8;
                self.push_byte(byte);
            }
            self.bit_left += BUF_BITS - n;
            self.bit_buf = value;
        }
    }

    fn put_bits_le_inner(&mut self, n: i32, value: u64) {
        // LE: bit_buf |= value << (BUF_BITS - bit_left); if n>=bit_left flush 8 bytes LE
        self.bit_buf |= value << (BUF_BITS - self.bit_left);
        if n >= self.bit_left {
            for k in 0..8 {
                let byte = (self.bit_buf >> (8 * k)) as u8;
                self.push_byte(byte);
            }
            self.bit_buf = value >> self.bit_left;
            self.bit_left += BUF_BITS;
        }
        self.bit_left -= n;
    }

    /// `put_bits32` — write exactly 32 bits.
    pub fn put_bits32(&mut self, value: u32) {
        if self.le {
            self.put_bits_le_inner(32, value as u64);
        } else {
            // BE path via generic (n=32 may be >= bit_left or <)
            self.put_bits(32, value as u64);
        }
    }

    /// `put_bits63` — write up to 63 bits (C splits into 32+rest for BE).
    pub fn put_bits63(&mut self, n: i32, value: u64) {
        if n < 0 || n > 63 {
            self.error = true;
            return;
        }
        if n <= 32 {
            self.put_bits(n, value);
        } else if self.le {
            self.put_bits(n, value);
            // note: LE inner handles n up to 63 via single insert+flush logic
        } else {
            // C BE put_bits63: put_bits(32, lo) then put_bits(n-32, hi) in
            // stream order (high bits first for n>32 calls with 64-bit buf?)
            // Upstream BE: 
            //   put_bits_no_assert(s, 32, value) if bit_left>... -- see header.
            // We route through the generic 64-bit accumulator which is
            // equivalent for all n<=63.
            self.put_bits(n, value);
        }
    }

    /// `put_bits64` — write up to 64 bits.
    pub fn put_bits64(&mut self, n: i32, value: u64) {
        if n < 0 || n > 64 {
            self.error = true;
            return;
        }
        if n == 64 {
            // two 32-bit halves in stream order
            if self.le {
                self.put_bits(32, value as u32 as u64);
                self.put_bits(32, (value >> 32) as u32 as u64);
            } else {
                self.put_bits(32, (value >> 32) as u32 as u64);
                self.put_bits(32, value as u32 as u64);
            }
            return;
        }
        self.put_bits63(n, value);
    }

    /// `put_bits_le(s, n, value)` — LE writer entry (n<=31 per C assert).
    pub fn put_bits_le(&mut self, n: i32, value: u64) {
        if !self.le {
            // switch this instance to LE semantics (C has it compile-time)
            self.le = true;
        }
        self.put_bits(n, value);
    }

    /// `flush_put_bits` (and `_le`): zero-pad to byte boundary.
    pub fn flush_put_bits(&mut self) {
        if self.le {
            while self.bit_left < BUF_BITS {
                self.push_byte(self.bit_buf as u8);
                self.bit_buf >>= 8;
                self.bit_left += 8;
            }
        } else {
            if self.bit_left < BUF_BITS {
                self.bit_buf <<= self.bit_left;
            }
            while self.bit_left < BUF_BITS {
                let byte = (self.bit_buf >> (BUF_BITS - 8)) as u8;
                self.push_byte(byte);
                self.bit_buf <<= 8;
                self.bit_left += 8;
            }
        }
        self.bit_left = BUF_BITS;
        self.bit_buf = 0;
    }

    /// `align_put_bits` — pad with 0 bits to byte boundary (without flushing
    /// the accumulator into a fresh alignment state beyond the pad).
    pub fn align_put_bits(&mut self) {
        let n = self.bit_left & 7;
        if n != 0 {
            self.put_bits(n, 0);
        }
    }

    /// `skip_put_bits(s, n)` — reserve n bits (zeros in our model; C leaves
    /// buffer contents untouched and caller backpatches).
    pub fn skip_put_bits(&mut self, n: i32) {
        self.put_bits(n, 0);
    }

    /// `skip_put_bytes(s, n)` — reserve n bytes (requires byte alignment).
    pub fn skip_put_bytes(&mut self, n: i32) {
        debug_assert_eq!(self.bit_left & 7, 0);
        if n < 0 {
            self.error = true;
            return;
        }
        for _ in 0..n {
            self.push_byte(0);
        }
    }

    /// `put_byte` convenience (byte-aligned write of a raw byte).
    pub fn put_byte(&mut self, b: u8) {
        self.put_bits(8, b as u64);
    }

    /// `put_bytes` bulk append (byte-aligned).
    pub fn put_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.put_byte(b);
        }
    }

    /// Finish: flush and return the complete byte vector.
    pub fn finish(mut self) -> Vec<u8> {
        self.flush_put_bits();
        self.buf
    }

    /// `set_put_bits_buffer_size` — advisory capacity (growable model:
    /// records the hint; overflow still safe).
    pub fn set_put_bits_buffer_size(&mut self, size: i32) {
        if size > 0 {
            self.capacity_hint = size as usize;
            if self.buf.capacity() < self.capacity_hint {
                self.buf.reserve(self.capacity_hint - self.buf.len());
            }
        }
    }

    /// Bytes left in a C-style fixed buffer of `buf_end` (for parity tests):
    /// `(buf_end - buf_ptr)*8 - BUF_BITS + bit_left`.
    #[must_use]
    pub fn put_bits_left(&self, buf_end_off: usize) -> i32 {
        (buf_end_off as i32 - self.buf_ptr as i32) * 8 - BUF_BITS + self.bit_left
    }

    /// Append raw bytes at the current byte position (`memcpy` +
    /// `skip_put_bytes` in `ff_copy_bits`). Requires byte alignment
    /// (`bit_left == BUF_BITS`, i.e. after `flush_put_bits`).
    pub fn put_bytes_at_ptr(&mut self, src: &[u8]) {
        debug_assert_eq!(self.bit_left, BUF_BITS);
        for &b in src {
            self.push_byte(b);
        }
    }
}

/// `ff_put_string` from `libavcodec/bitstream.c`: write a NUL-terminated
/// string (`string` is read up to its first NUL byte), optionally
/// including the terminating NUL.
pub fn ff_put_string(pb: &mut PutBitContext, string: &[u8], terminate_string: bool) {
    for &ch in string {
        if ch == 0 {
            break;
        }
        pb.put_bits(8, ch as u64);
    }
    if terminate_string {
        pb.put_bits(8, 0);
    }
}

/// `AV_RB16` with zero-fill past the end (C relies on input padding).
#[inline]
fn rb16(src: &[u8], off: usize) -> u16 {
    let hi = src.get(off).copied().unwrap_or(0);
    let lo = src.get(off + 1).copied().unwrap_or(0);
    ((hi as u16) << 8) | lo as u16
}

/// `ff_copy_bits` from `libavcodec/bitstream.c`: append `length` bits
/// from `src` (MSB-first) to `pb`.
///
/// Literal port of the release/9.1 function for the reference build
/// (`CONFIG_SMALL == 0`). The fast path (16+ words and 32-bit aligned
/// output) copies whole bytes; the slow path writes 16-bit words. Both
/// produce identical bits. `put_bits` masks the trailing partial word
/// exactly like upstream (`AV_RB16(...) >> (16 - bits)`), except that a
/// zero-bit tail does not read past `src` (C would overread its padding).
pub fn ff_copy_bits(pb: &mut PutBitContext, src: &[u8], length: i32) {
    if length <= 0 {
        return;
    }
    let length = length as usize;
    let words = length >> 4;
    let bits = length & 15;
    let mut i = 0usize;

    if words < 16 || pb.put_bits_count() & 7 != 0 {
        for k in 0..words {
            pb.put_bits(16, rb16(src, 2 * k) as u64);
        }
    } else {
        while pb.put_bits_count() & 31 != 0 {
            pb.put_bits(8, src.get(i).copied().unwrap_or(0) as u64);
            i += 1;
        }
        pb.flush_put_bits();
        // memcpy(put_bits_ptr(pb), src + i, 2*words - i) followed by
        // skip_put_bytes. A short src is zero-filled here (C would read
        // out of bounds; callers pass at least ceil(length/8) bytes).
        let end = 2 * words;
        let avail = end.min(src.len());
        if i < avail {
            pb.put_bytes_at_ptr(&src[i..avail]);
        }
        for _ in avail..end {
            pb.put_bytes_at_ptr(&[0]);
        }
    }

    if bits != 0 {
        pb.put_bits(bits as i32, (rb16(src, 2 * words) >> (16 - bits)) as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::GetBitContext;

    #[test]
    fn be_golden_bytes() {
        let mut pb = PutBitContext::new();
        pb.put_bits(3, 0b101);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xA0]);

        let mut pb = PutBitContext::new();
        pb.put_bits(8, 0xDE);
        pb.put_bits(8, 0xAD);
        pb.put_bits(4, 0xB);
        // C put_bits_count counts buffered bits before flush (20); after
        // flush it counts flushed bytes*8 (24) since bit_left resets.
        assert_eq!(pb.put_bits_count(), 20);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xDE, 0xAD, 0xB0]);
        assert_eq!(pb.put_bits_count(), 24);

        // wide write crossing the accumulator boundary
        let mut pb = PutBitContext::new();
        pb.put_bits32(0xDEAD_BEEF);
        pb.put_bits(8, 0x42);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xDE, 0xAD, 0xBE, 0xEF, 0x42]);
    }

    #[test]
    fn le_golden_bytes() {
        let mut pb = PutBitContext::new_le();
        pb.put_bits(3, 0b101); // LSB-first: bits 1,0,1 -> byte 0b00000101
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0x05]);

        let mut pb = PutBitContext::new_le();
        pb.put_bits(8, 0xAD);
        pb.put_bits(4, 0xB); // low nibble next -> byte 0xB0 low bits... stream: AD then B in low nibble of next byte
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xAD, 0x0B]);
    }

    #[test]
    fn roundtrip_be_le() {
        // BE write -> BE read identity over mixed widths
        let mut pb = PutBitContext::new();
        pb.put_bits(1, 1);
        pb.put_bits(5, 0b01101);
        pb.put_bits32(0xCAFEBABE);
        pb.put_bits(3, 0b101);
        pb.put_bits63(40, 0x1122334455);
        pb.put_bits(7, 99);
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.get_bits(5), 0b01101);
        assert_eq!(gb.get_bits_long(32), 0xCAFEBABE);
        assert_eq!(gb.get_bits(3), 0b101);
        assert_eq!(gb.get_bits_long(32) << 8 | gb.get_bits(8), 0x1122334455u64 as u32);
        // simpler: re-read the 40 bits via two reads
        let mut gb2 = GetBitContext::init_get_bits(&bytes);
        gb2.skip_bits(1 + 5 + 32 + 3);
        let hi = gb2.get_bits_long(32);
        let lo = gb2.get_bits(8);
        assert_eq!(((hi as u64) << 8) | lo as u64, 0x1122334455);
        assert_eq!(gb2.get_bits(7), 99);

        // LE write -> LE read
        let mut pb = PutBitContext::new_le();
        pb.put_bits(4, 0xA);
        pb.put_bits(12, 0xBCD);
        pb.put_bits32(0x12345678);
        pb.flush_put_bits();
        let bytes = pb.output().to_vec();
        let mut gb = GetBitContext::init_get_bits(&bytes);
        assert_eq!(gb.get_bits_le(4), 0xA);
        assert_eq!(gb.get_bits_le(12), 0xBCD);
        assert_eq!(gb.get_bits_le(32), 0x12345678);
        assert!(!pb.error());
    }

    #[test]
    fn align_and_skip() {
        let mut pb = PutBitContext::new();
        pb.put_bits(3, 0b111);
        pb.align_put_bits();
        assert_eq!(pb.put_bytes_count(true), 1);
        pb.put_bits(8, 0x7F);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0xE0, 0x7F]);

        let mut pb = PutBitContext::new();
        pb.skip_put_bits(8); // reserves a zero byte
        pb.put_bits(8, 0x42);
        pb.flush_put_bits();
        assert_eq!(pb.output(), &[0x00, 0x42]);
    }

    #[test]
    fn error_flag_on_bad_n() {
        let mut pb = PutBitContext::new();
        pb.put_bits(-1, 0);
        assert!(pb.error());
        let mut pb = PutBitContext::new();
        pb.put_bits(65, 0);
        assert!(pb.error());
    }
}
