//! `GetBitContext` — bit-exact port of `libavcodec/get_bits.h` (BE default,
//! LE variants) in checked mode.
//!
//! State mirrors C exactly: `index` (bits consumed), `size_in_bits`,
//! `size_in_bits_plus8`. Reads use a 32-bit cache window rebuilt from the
//! underlying bytes on every call (no stale-cache bugs possible); results
//! are identical to the C cache machine because the cache is a pure
//! function of `(buffer, index)`.
//!
//! Checked-mode semantics (upstream default):
//! - `index` clamps at `size_in_bits_plus8` on skip.
//! - Reading past the end yields 0-filled bits (cache reads 0 beyond the
//!   padded region). The 8 padding bits of `size_in_bits_plus8` model the
//!   C overread allowance.

use rustmpeg_util::error::AVERROR_INVALIDDATA;

/// `GetBitContext`.
#[derive(Debug, Clone, Copy)]
pub struct GetBitContext<'a> {
    buffer: &'a [u8],
    index: i32,
    size_in_bits: i32,
    size_in_bits_plus8: i32,
}

impl<'a> GetBitContext<'a> {
    /// `init_get_bits(s, buf, buf_size)` — buf_size in bytes.
    #[must_use]
    pub fn init_get_bits(buffer: &'a [u8]) -> Self {
        let size_in_bits = (buffer.len() as i64 * 8) as i32;
        Self {
            buffer,
            index: 0,
            size_in_bits,
            size_in_bits_plus8: size_in_bits + 8,
        }
    }

    /// `init_get_bits_by_ref` / struct copy (speculative reparse).
    #[must_use]
    pub fn clone_ctx(&self) -> Self {
        *self
    }

    /// Underlying buffer.
    #[inline]
    pub fn buffer(&self) -> &'a [u8] {
        self.buffer
    }

    /// `get_bits_count`.
    #[inline]
    pub const fn get_bits_count(&self) -> i32 {
        self.index
    }

    /// `get_bits_bytesize(s, round_up)`.
    #[inline]
    pub const fn get_bits_bytesize(&self, round_up: bool) -> i32 {
        (self.size_in_bits + if round_up { 7 } else { 0 }) >> 3
    }

    /// Bits remaining (`size_in_bits - index`); may be negative after
    /// clamped overreads, exactly like C.
    #[inline]
    pub const fn bits_left(&self) -> i32 {
        self.size_in_bits - self.index
    }

    /// Rebuild the BE 32-bit cache at the current index, mirroring C's
    /// `UPDATE_CACHE_BE_EXT(name, gb, 64, 32)`:
    /// `cache = (uint32_t)(AV_RB64(buf + idx>>3) << (idx&7) >> (64-32))`.
    /// The 64-bit load is essential: with a bit offset, the 32-bit window
    /// spans FIVE source bytes. Next bit is the cache MSB. Bytes past the
    /// end read as 0 (C relies on caller padding; checked mode zero-fills).
    fn cache_be(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= (self.buffer_at(byte_pos + k) as u64) << (56 - 8 * k);
        }
        (v << shift >> 32) as u32
    }

    /// LE twin: `(uint32_t)(AV_RL64(buf + idx>>3) >> (idx&7))` (LE_EXT 64→32).
    /// LSB = next bit.
    fn cache_le(&self) -> u32 {
        let byte_pos = (self.index >> 3) as usize;
        let shift = (self.index & 7) as u32;
        let mut v: u64 = 0;
        for k in 0..8 {
            v |= (self.buffer_at(byte_pos + k) as u64) << (8 * k);
        }
        (v >> shift) as u32
    }

    #[inline]
    fn buffer_at(&self, i: usize) -> u8 {
        // The +8 padding bits let cache reads touch up to 1 byte past the
        // logical end; beyond the slice we supply 0 (C relies on caller
        // padding; checked mode zero-fills).
        self.buffer.get(i).copied().unwrap_or(0)
    }

    #[inline]
    fn skip_counter(&mut self, n: i32) {
        // SKIP_COUNTER: index = min(size_in_bits_plus8, index + n)
        let next = self.index + n;
        self.index = if next < self.size_in_bits_plus8 {
            next
        } else {
            self.size_in_bits_plus8
        };
    }

    /// `skip_bits_long` (checked): `index += clip(n, -index, size+8-index)`.
    pub fn skip_bits_long(&mut self, n: i32) {
        let lo = -self.index;
        let hi = self.size_in_bits_plus8 - self.index;
        let clamped = if n < lo {
            lo
        } else if n > hi {
            hi
        } else {
            n
        };
        self.index += clamped;
    }

    /// `get_bits(s, n)`, 1..=31 (25 per C assert; we support up to 32).
    /// n==0 returns 0 without consuming (get_bitsz semantics).
    pub fn get_bits(&mut self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        if n <= 25 {
            let tmp = self.show_bits(n);
            self.skip_counter(n);
            tmp
        } else {
            // get_bits_long path: 32-bit cache, SHOW_UBITS with n up to 32.
            let tmp = if n == 32 {
                self.cache_be()
            } else {
                self.cache_be() >> (32 - n as u32)
            };
            self.skip_counter(n);
            tmp
        }
    }

    /// `get_bits_le(s, n)`.
    pub fn get_bits_le(&mut self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        let tmp = self.cache_le() & mask;
        self.skip_counter(n);
        tmp
    }

    /// `get_bits_long(s, n)`, 0..=32.
    pub fn get_bits_long(&mut self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n == 0 {
            return 0;
        }
        if n <= 25 {
            return self.get_bits(n);
        }
        self.get_bits(n)
    }

    /// `get_bitsz(s, n)` — 0 if n==0 else get_bits.
    #[inline]
    pub fn get_bitsz(&mut self, n: i32) -> u32 {
        if n == 0 { 0 } else { self.get_bits(n) }
    }

    /// `show_bits(s, n)`, 1..=32 — peek without consuming.
    pub fn show_bits(&self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        if n == 32 {
            self.cache_be()
        } else {
            self.cache_be() >> (32 - n as u32)
        }
    }

    /// `show_bits_le(s, n)`.
    pub fn show_bits_le(&self, n: i32) -> u32 {
        debug_assert!((0..=32).contains(&n));
        if n <= 0 {
            return 0;
        }
        let mask = if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
        self.cache_le() & mask
    }

    /// `show_bits_long(s, n)`, 0..=32 (CACHED reader helper).
    pub fn show_bits_long(&self, n: i32) -> u32 {
        self.show_bits(n)
    }

    /// `get_sbits(s, n)` — sign-extended read (NEG_SSR32).
    pub fn get_sbits(&mut self, n: i32) -> i32 {
        debug_assert!((1..=32).contains(&n));
        let tmp = self.show_bits(n);
        self.skip_counter(n);
        sign_extend32(tmp, n)
    }

    /// `get_sbits_le(s, n)`.
    pub fn get_sbits_le(&mut self, n: i32) -> i32 {
        debug_assert!((1..=32).contains(&n));
        let tmp = self.show_bits_le(n);
        self.skip_counter(n);
        sign_extend32(tmp, n)
    }

    /// `get_xbits(s, n)` — MPEG-1 dc-style VLC (sign bit + magnitude with
    /// no MSB): literal port, `sign = ~cache >> 31` (arithmetic),
    /// result `(NEG_USR32(sign ^ cache, n) ^ sign) - sign` where
    /// `NEG_USR32(a,s) = (uint32)a >> (32-s)` (libavcodec/mathops.h).
    /// Decoded range for width n: MSB=1 → `+bits`, MSB=0 → `bits - 2^n`
    /// (e.g. n=4: "1010"→10, "0010"→-13).
    pub fn get_xbits(&mut self, n: i32) -> i32 {
        debug_assert!((1..=25).contains(&n));
        let cache = self.cache_be() as i32;
        let sign: i32 = (!cache) >> 31;
        self.skip_counter(n);
        let v = (((sign ^ cache) as u32) >> (32 - n as u32)) as i32;
        (v ^ sign) - sign
    }

    /// `get_xbits_le(s, n)`.
    pub fn get_xbits_le(&mut self, n: i32) -> i32 {
        debug_assert!((1..=25).contains(&n));
        let cache = self.cache_le() as i32;
        let sign = sign_extend32((!cache) as u32, n) >> 31;
        self.skip_counter(n);
        let v = (((sign ^ cache) as u32) & mask32(n)) as i32;
        (v ^ sign) - sign
    }

    /// `get_bits1` (fast single-bit).
    pub fn get_bits1(&mut self) -> u32 {
        self.get_bits(1)
    }

    /// `show_bits1`.
    pub fn show_bits1(&self) -> u32 {
        self.show_bits(1)
    }

    /// `skip_bits1`.
    #[inline]
    pub fn skip_bits1(&mut self) {
        self.skip_bits(1);
    }

    /// `skip_bits(s, n)` — clamped advance.
    pub fn skip_bits(&mut self, n: i32) {
        debug_assert!(n >= 0);
        self.skip_counter(n);
    }

    /// `skip_bits_long` alias used by golomb paths.
    #[inline]
    pub fn skip_bits_long_clamped(&mut self, n: i32) {
        self.skip_bits_long(n);
    }

    /// `align_get_bits` — skip to next byte boundary.
    pub fn align_get_bits(&mut self) {
        let skip = (-self.index) & 7;
        self.skip_counter(skip);
    }

    /// Byte position of the next read (`index >> 3`); pairs with
    /// `get_bits_count` used by `ff_copy_bits`-style consumers.
    #[inline]
    pub const fn byte_position(&self) -> i32 {
        self.index >> 3
    }

    /// Remaining bytes including the partial byte (`get_bits_bytesize`).
    #[inline]
    pub const fn bytes_left_rounded(&self) -> i32 {
        self.get_bits_bytesize(true)
    }

    /// Checked sub-read: like `get_bits` but validates `n` and reports
    /// invalid n as AVERROR_INVALIDDATA (for fallible parser code).
    pub fn get_bits_checked(&mut self, n: i32) -> Result<u32, i32> {
        if !(0..=32).contains(&n) {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(self.get_bits(n))
    }
}

/// `NEG_USR32(a, n) = -(a >> (32-n))` overflow-free unsigned extraction is
/// folded into show_bits; sign-extend helper (`sign_extend` in common.h):
#[inline]
pub const fn sign_extend32(v: u32, n: i32) -> i32 {
    if n >= 32 {
        v as i32
    } else {
        let shift = 32 - n as u32;
        ((v << shift) as i32) >> shift
    }
}

#[inline]
const fn mask32(n: i32) -> u32 {
    if n >= 32 { u32::MAX } else { (1u32 << n) - 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn be_reads_golden() {
        // 0xA6 = 1010 0110
        let mut gb = GetBitContext::init_get_bits(&[0xA6]);
        assert_eq!(gb.get_bits(1), 1);
        assert_eq!(gb.get_bits(3), 0b010);
        assert_eq!(gb.get_bits(4), 0b0110);
        assert_eq!(gb.get_bits_count(), 8);
        // past-end: padding bits read as 0, index clamps at size+8
        assert_eq!(gb.get_bits(4), 0);
        assert_eq!(gb.get_bits_count(), 12);
        assert_eq!(gb.get_bits(8), 0);
        assert_eq!(gb.get_bits_count(), 16); // size_in_bits_plus8 = 16
        assert_eq!(gb.get_bits(8), 0);
        assert_eq!(gb.get_bits_count(), 16); // clamped
        assert_eq!(gb.bits_left(), -8);
    }

    #[test]
    fn be_multi_byte_and_peek() {
        let data = [0xDE, 0xAD, 0xBE, 0xEF];
        let mut gb = GetBitContext::init_get_bits(&data);
        assert_eq!(gb.show_bits(16), 0xDEAD);
        assert_eq!(gb.get_bits_count(), 0);
        assert_eq!(gb.get_bits(12), 0xDEA);
        assert_eq!(gb.show_bits(4), 0xD);
        assert_eq!(gb.get_bits(4), 0xD);
        assert_eq!(gb.get_bits(16), 0xBEEF);
        // 32-bit read
        let mut gb2 = GetBitContext::init_get_bits(&data);
        assert_eq!(gb2.get_bits_long(32), 0xDEAD_BEEF);
        assert_eq!(gb2.get_bits_long(32), 0);
    }

    #[test]
    fn le_reads_golden() {
        // LE: bits consumed LSB-first from the little-endian word stream.
        // bytes [0xA6] = 1010 0110 -> LSB first: 0,1,1,0,0,1,0,1
        let mut gb = GetBitContext::init_get_bits(&[0xA6]);
        assert_eq!(gb.get_bits_le(1), 0);
        assert_eq!(gb.get_bits_le(3), 0b011);
        // After consuming 4 bits (indices 0..3), remaining bits 4..7 = 0,1,0,1
        // LSB-first value = bit4 + bit5<<1 + bit6<<2 + bit7<<3 = 0+2+0+8 = 10
        assert_eq!(gb.show_bits_le(4), 10);
        assert_eq!(gb.get_bits_le(4), 10);
        assert_eq!(gb.get_bits_count(), 8);
    }

    #[test]
    fn signed_and_xbits() {
        // get_sbits: 0b1110 in 4 bits = -2
        let mut gb = GetBitContext::init_get_bits(&[0xE0]); // 1110 0000
        assert_eq!(gb.get_sbits(4), -2);
        let mut gb = GetBitContext::init_get_bits(&[0x70]); // 0111 0000
        assert_eq!(gb.get_sbits(4), 7);
        // get_xbits (C formula): "1xxx" -> +xxx_full, "0xxx" -> xxx_full - 2^n.
        // n=4: "1010" -> 10, "0010" -> 2-16 = -14? No: brute-forced C gives
        // "0010" -> -13 (usr=13 after sign xor, see NEG_USR32 port). Assert C values:
        let b1 = [0b0010_0000u8];
        let mut gb = GetBitContext::init_get_bits(&b1);
        assert_eq!(gb.get_xbits(4), -13);
        let b2 = [0b1010_0000u8];
        let mut gb = GetBitContext::init_get_bits(&b2);
        assert_eq!(gb.get_xbits(4), 10);
        let b3 = [0b0000_0000u8];
        let mut gb = GetBitContext::init_get_bits(&b3);
        assert_eq!(gb.get_xbits(4), -15);
        let b4 = [0b1111_0000u8];
        let mut gb = GetBitContext::init_get_bits(&b4);
        assert_eq!(gb.get_xbits(4), 15);
    }

    #[test]
    fn skip_and_align() {
        let mut gb = GetBitContext::init_get_bits(&[0xFF, 0xFF, 0xFF]);
        gb.skip_bits(5);
        assert_eq!(gb.show_bits(3), 0b111);
        gb.align_get_bits();
        assert_eq!(gb.get_bits_count(), 8);
        gb.skip_bits_long(100);
        assert_eq!(gb.get_bits_count(), 32); // 24+8 clamp
        gb.skip_bits_long(-100);
        assert_eq!(gb.get_bits_count(), 0);
        assert_eq!(gb.get_bits_bytesize(true), 3);
        assert_eq!(gb.get_bits_bytesize(false), 3);
    }

    #[test]
    fn bitsz_zero() {
        let mut gb = GetBitContext::init_get_bits(&[0xAB]);
        assert_eq!(gb.get_bitsz(0), 0);
        assert_eq!(gb.get_bits_count(), 0);
        assert_eq!(gb.get_bitsz(4), 0xA);
    }
}
