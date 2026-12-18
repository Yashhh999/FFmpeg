//! LZW encoder - literal port of `libavcodec/lzwenc.c`, for both the TIFF
//! (MSB-first codes, `FF_LZW_TIFF`) and GIF (LSB-first, `FF_LZW_GIF`) modes.
//!
//! The encoder keeps upstream's 16411-entry open-addressing hash table of
//! `(prefix, suffix) -> code` pairs and its exact resizing rule: the code
//! width grows when the table reaches `1 << bits` (TIFF) or one more than
//! that (GIF), and the table is cleared when it reaches `maxcode - 1`.

use rustmpeg_bitstream::writer::PutBitContext;

const LZW_MAXBITS: i32 = 12;
const LZW_HASH_SIZE: i32 = 16411;
const LZW_HASH_SHIFT: i32 = 6;

const LZW_PREFIX_EMPTY: i32 = -1;
const LZW_PREFIX_FREE: i32 = -2;

/// One code in the hash table (`Code`).
#[derive(Clone, Copy, Default)]
struct LzwCode {
    /// Hash code of the prefix, `LZW_PREFIX_EMPTY` or `LZW_PREFIX_FREE`.
    hash_prefix: i32,
    /// LZW code.
    code: i32,
    /// Last character in the code block.
    suffix: u8,
}

/// `FF_LZW_MODES`: GIF first, TIFF second.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LzwMode {
    Gif = 0,
    Tiff = 1,
}

impl Default for LzwMode {
    fn default() -> Self {
        Self::Gif
    }
}

/// `LZWEncodeState`.
#[derive(Default)]
pub struct LzwEncoder {
    clear_code: i32,
    end_code: i32,
    tab: Vec<LzwCode>,
    tabsize: i32,
    bits: i32,
    bufsize: i32,
    pb: PutBitContext,
    maxbits: i32,
    maxcode: i32,
    output_bytes: i32,
    last_code: i32,
    mode: LzwMode,
    little_endian: bool,
}

/// Hash function adding a character.
fn hash(mut head: i32, add: i32) -> i32 {
    head ^= add << LZW_HASH_SHIFT;
    if head >= LZW_HASH_SIZE {
        head -= LZW_HASH_SIZE;
    }
    head
}

/// Hash function calculating the next hash value.
fn hash_next(mut head: i32, offset: i32) -> i32 {
    head -= offset;
    if head < 0 {
        head += LZW_HASH_SIZE;
    }
    head
}

/// Hash function calculating the hash offset.
fn hash_offset(head: i32) -> i32 {
    if head != 0 { LZW_HASH_SIZE - head } else { 1 }
}

impl LzwEncoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            tab: vec![LzwCode::default(); LZW_HASH_SIZE as usize],
            last_code: LZW_PREFIX_EMPTY,
            ..Self::default()
        }
    }

    /// Write one code to the stream (`writeCode`).
    fn write_code(&mut self, c: i32) {
        let bits = self.bits;
        if self.little_endian {
            self.pb.put_bits_le(bits, c as u64);
        } else {
            self.pb.put_bits(bits, c as u64);
        }
    }

    /// Find the LZW code for a block (`findCode`): the hash slot holding it,
    /// or the free slot where it would be inserted.
    fn find_code(&self, c: u8, hash_prefix: i32) -> i32 {
        let mut h = hash(hash_prefix.max(0), i32::from(c));
        let offset = hash_offset(h);
        while self.tab[h as usize].hash_prefix != LZW_PREFIX_FREE {
            if self.tab[h as usize].suffix == c && self.tab[h as usize].hash_prefix == hash_prefix {
                return h;
            }
            h = hash_next(h, offset);
        }
        h
    }

    /// Add a block to the LZW code table (`addCode`).
    fn add_code(&mut self, c: u8, hash_prefix: i32, hash_code: i32) {
        let entry = &mut self.tab[hash_code as usize];
        entry.code = self.tabsize;
        entry.suffix = c;
        entry.hash_prefix = hash_prefix;

        self.tabsize += 1;

        if self.tabsize >= (1 << self.bits) + i32::from(self.mode == LzwMode::Gif) {
            self.bits += 1;
        }
    }

    /// Clear the LZW code table (`clearTable`).
    fn clear_table(&mut self) {
        let clear = self.clear_code;
        self.write_code(clear);
        self.bits = 9;
        for e in &mut self.tab {
            e.hash_prefix = LZW_PREFIX_FREE;
        }
        for i in 0..256i32 {
            let h = hash(0, i) as usize;
            self.tab[h].code = i;
            self.tab[h].suffix = i as u8;
            self.tab[h].hash_prefix = LZW_PREFIX_EMPTY;
        }
        self.tabsize = 258;
    }

    /// Number of bytes written since the last call (`writtenBytes`).
    fn written_bytes(&mut self) -> i32 {
        let mut ret = self.pb.put_bytes_count(false);
        ret -= self.output_bytes;
        self.output_bytes += ret;
        ret
    }

    /// `ff_lzw_encode_init()`: `maxbits` in `9..=12`.
    pub fn init(&mut self, outsize: i32, maxbits: i32, mode: LzwMode, little_endian: bool) {
        self.clear_code = 256;
        self.end_code = 257;
        self.maxbits = maxbits.clamp(9, LZW_MAXBITS);
        self.pb = PutBitContext::with_capacity(outsize.max(0) as usize);
        self.bufsize = outsize;
        self.maxcode = 1 << self.maxbits;
        self.output_bytes = 0;
        self.last_code = LZW_PREFIX_EMPTY;
        self.bits = 9;
        self.mode = mode;
        self.little_endian = little_endian;
    }

    /// `ff_lzw_encode()`: returns the number of bytes written, or -1 when the
    /// output buffer is too small for the input.
    pub fn encode(&mut self, inbuf: &[u8]) -> i32 {
        if inbuf.len() as i64 * 3 > i64::from(self.bufsize - self.output_bytes) * 2 {
            return -1;
        }

        if self.last_code == LZW_PREFIX_EMPTY {
            self.clear_table();
        }

        for &c in inbuf {
            let mut code = self.find_code(c, self.last_code);
            if self.tab[code as usize].hash_prefix == LZW_PREFIX_FREE {
                let last = self.last_code;
                self.write_code(last);
                self.add_code(c, last, code);
                code = hash(0, i32::from(c));
            }
            self.last_code = self.tab[code as usize].code;
            if self.tabsize >= self.maxcode - 1 {
                self.clear_table();
            }
        }

        self.written_bytes()
    }

    /// `ff_lzw_encode_flush()`: writes the pending code and the end code.
    pub fn flush(&mut self) -> i32 {
        if self.last_code != -1 {
            let last = self.last_code;
            self.write_code(last);
        }
        let end = self.end_code;
        self.write_code(end);
        if self.mode == LzwMode::Gif {
            if self.little_endian {
                self.pb.put_bits_le(1, 0);
            } else {
                self.pb.put_bits(1, 0);
            }
        }
        self.pb.flush_put_bits();
        self.last_code = -1;
        self.written_bytes()
    }

    /// The encoded bytes (complete bytes only until [`Self::flush`]).
    #[must_use]
    pub fn output(&self) -> &[u8] {
        self.pb.output()
    }
}
