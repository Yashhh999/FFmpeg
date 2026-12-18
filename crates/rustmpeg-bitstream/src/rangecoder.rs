//! Range coder â€” literal port of `libavcodec/rangecoder.c` and the
//! inline functions of `libavcodec/rangecoder.h`.
//!
//! Upstream `RangeCoder` is a single struct used by both encoder and
//! decoder over a caller-provided `uint8_t *` window. This port keeps
//! the same fields and arithmetic, but the window is an owned
//! `Vec<u8>` plus positions:
//!
//! - the encoder writes at `bytestream` and grows the vector instead of
//!   running past the caller's buffer (C would corrupt memory; callers
//!   are expected to size the buffer, exactly as upstream);
//! - the decoder is initialized from a byte slice, which is copied in.
//!
//! All arithmetic is C `int` arithmetic on 32-bit two's-complement
//! values: places where C relies on wrapping/UB are `wrapping_*` here.
//! `av_assert*` checks are omitted (they exist only for internal
//! consistency and would panic; no range-coder input can be trusted to
//! satisfy them).
//!
//! Not ported: nothing from `rangecoder.c` is missing. `ff_rac_terminate`
//! version 0/1, `ff_build_rac_states`, `ff_init_range_{encoder,decoder}`,
//! `renorm_encoder`, `get_rac_count`, `put_rac`, `refill` and `get_rac`
//! are all present.

/// `MAX_OVERREAD` from `rangecoder.h`.
pub const MAX_OVERREAD: i32 = 2;

/// `struct RangeCoder` (`low`/`range`/`outstanding_*`/state tables plus
/// the bytestream window).
#[derive(Clone)]
pub struct RangeCoder {
    pub low: i32,
    pub range: i32,
    pub outstanding_count: i32,
    pub outstanding_byte: i32,
    pub zero_state: [u8; 256],
    pub one_state: [u8; 256],
    /// `bytestream_start` (always 0 in the owned-window model).
    bytestream_start: usize,
    /// `bytestream` read/write position.
    bytestream: usize,
    /// `bytestream_end` for the decoder (encoder writes grow past it).
    bytestream_end: usize,
    buffer: Vec<u8>,
    pub overread: i32,
}

impl std::fmt::Debug for RangeCoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeCoder")
            .field("low", &self.low)
            .field("range", &self.range)
            .field("outstanding_count", &self.outstanding_count)
            .field("outstanding_byte", &self.outstanding_byte)
            .field("bytestream", &self.bytestream)
            .field("bytestream_end", &self.bytestream_end)
            .field("overread", &self.overread)
            .finish_non_exhaustive()
    }
}

impl RangeCoder {
    fn zeroed() -> Self {
        Self {
            low: 0,
            range: 0,
            outstanding_count: 0,
            outstanding_byte: 0,
            zero_state: [0; 256],
            one_state: [0; 256],
            bytestream_start: 0,
            bytestream: 0,
            bytestream_end: 0,
            buffer: Vec::new(),
            overread: 0,
        }
    }

    /// `ff_init_range_encoder(c, buf, buf_size)` over an owned buffer.
    pub fn new_encoder(buf: Vec<u8>) -> Self {
        let mut c = Self::zeroed();
        c.init_range_encoder(buf);
        c
    }

    /// `ff_init_range_decoder(c, buf, buf_size)` over an owned copy of
    /// `buf`.
    pub fn new_decoder(buf: &[u8]) -> Self {
        let mut c = Self::zeroed();
        c.init_range_decoder(buf);
        c
    }

    /// `ff_init_range_encoder`.
    pub fn init_range_encoder(&mut self, buf: Vec<u8>) {
        self.bytestream_start = 0;
        self.bytestream = 0;
        self.bytestream_end = buf.len();
        self.buffer = buf;
        self.low = 0;
        self.range = 0xFF00;
        self.outstanding_count = 0;
        self.outstanding_byte = -1;
    }

    /// `ff_init_range_decoder` (calls the encoder init first, as
    /// upstream).
    pub fn init_range_decoder(&mut self, buf: &[u8]) {
        self.init_range_encoder(buf.to_vec());
        let b0 = self.buffer.get(self.bytestream).copied().unwrap_or(0);
        let b1 = self.buffer.get(self.bytestream + 1).copied().unwrap_or(0);
        self.low = ((b0 as i32) << 8) | b1 as i32; // AV_RB16
        self.bytestream += 2;
        self.overread = 0;
        if self.low >= 0xFF00 {
            self.low = 0xFF00;
            self.bytestream_end = self.bytestream;
        }
    }

    /// Bytes written so far (`bytestream - bytestream_start`), i.e. the
    /// value `ff_rac_terminate` returns.
    #[must_use]
    pub fn written(&self) -> i32 {
        (self.bytestream - self.bytestream_start) as i32
    }

    /// Encoded output (`buf[0 .. bytestream]`).
    #[must_use]
    pub fn output(&self) -> &[u8] {
        &self.buffer[..self.bytestream.min(self.buffer.len())]
    }

    /// Position of the bytestream pointer (tests/diagnostics).
    #[must_use]
    pub fn bytestream_pos(&self) -> usize {
        self.bytestream
    }

    #[inline]
    fn write_at(&mut self, pos: usize, b: u8) {
        if pos < self.buffer.len() {
            self.buffer[pos] = b;
        } else {
            // Owned-window model: the window grows on demand. Only the
            // next position can be reached (`bytestream` never jumps).
            if pos > self.buffer.len() {
                self.buffer.resize(pos, 0);
            }
            self.buffer.push(b);
        }
    }

    /// `renorm_encoder` (rangecoder.h). Note the unsigned comparison:
    /// `c->low - 0xFF01 >= 0x10000 - 0xFF01U` compares the int
    /// difference against `0xFF` after conversion to unsigned.
    pub fn renorm_encoder(&mut self) {
        if self.low.wrapping_sub(0xFF01) as u32 >= 0xFF {
            let mask = self.low.wrapping_sub(0xFF01) >> 31; // 0 or -1
            let byte = (self.outstanding_byte.wrapping_add(1).wrapping_add(mask)) as u8;
            self.write_at(self.bytestream, byte);
            if self.outstanding_byte >= 0 {
                self.bytestream += 1;
            }
            while self.outstanding_count > 0 {
                self.write_at(self.bytestream, mask as u8);
                self.bytestream += 1;
                self.outstanding_count -= 1;
            }
            self.outstanding_byte = self.low >> 8;
        } else {
            self.outstanding_count += 1;
        }

        self.low = (self.low & 0xFF) << 8;
        self.range = self.range.wrapping_shl(8);
    }

    /// `get_rac_count`.
    #[must_use]
    pub fn get_rac_count(&self) -> i32 {
        let mut x = (self.bytestream - self.bytestream_start) as i32 + self.outstanding_count;
        if self.outstanding_byte >= 0 {
            x += 1;
        }
        8 * x - av_log2(self.range)
    }

    /// `put_rac`. `bit == 0` encodes zero, anything else encodes one.
    pub fn put_rac(&mut self, state: &mut u8, bit: i32) {
        let range1 = (self.range.wrapping_mul(*state as i32)) >> 8;

        if bit == 0 {
            self.range = self.range.wrapping_sub(range1);
            *state = self.zero_state[*state as usize];
        } else {
            self.low = self.low.wrapping_add(self.range.wrapping_sub(range1));
            self.range = range1;
            *state = self.one_state[*state as usize];
        }

        if self.range < 0x100 {
            self.renorm_encoder();
        }
    }

    /// `refill`.
    pub fn refill(&mut self) {
        self.range = self.range.wrapping_shl(8);
        self.low = self.low.wrapping_shl(8);
        if self.bytestream < self.bytestream_end {
            self.low = self.low.wrapping_add(self.buffer[self.bytestream] as i32);
            self.bytestream += 1;
        } else {
            self.overread += 1;
        }
    }

    /// `get_rac` returns the decoded bit (0 or 1).
    #[must_use]
    pub fn get_rac(&mut self, state: &mut u8) -> i32 {
        let range1 = (self.range.wrapping_mul(*state as i32)) >> 8;

        self.range = self.range.wrapping_sub(range1);
        if self.low < self.range {
            *state = self.zero_state[*state as usize];
            if self.range < 0x100 {
                self.refill();
            }
            0
        } else {
            self.low = self.low.wrapping_sub(self.range);
            *state = self.one_state[*state as usize];
            self.range = range1;
            if self.range < 0x100 {
                self.refill();
            }
            1
        }
    }

    /// `ff_build_rac_states(c, factor, max_p)`.
    pub fn build_rac_states(&mut self, factor: i32, max_p: i32) {
        let one: i64 = 1 << 32;
        let mut p: i64;
        let mut last_p8: i32;

        self.zero_state = [0; 256];
        self.one_state = [0; 256];

        last_p8 = 0;
        p = one / 2;
        for _ in 0..128 {
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= last_p8 {
                p8 = last_p8 + 1;
            }
            if last_p8 != 0 && last_p8 < 256 && p8 <= max_p {
                self.one_state[last_p8 as usize] = p8 as u8;
            }

            p += ((one - p) * factor as i64 + one / 2) >> 32;
            last_p8 = p8;
        }

        for i in (256i32.wrapping_sub(max_p))..=max_p {
            // Out-of-range indices cannot occur for the upstream callers
            // (max_p <= 256); C would index out of bounds.
            if !(0..256).contains(&i) {
                continue;
            }
            if self.one_state[i as usize] != 0 {
                continue;
            }

            p = (i as i64 * one + 128) >> 8;
            p += ((one - p) * factor as i64 + one / 2) >> 32;
            let mut p8 = ((256 * p + one / 2) >> 32) as i32;
            if p8 <= i {
                p8 = i + 1;
            }
            if p8 > max_p {
                p8 = max_p;
            }
            self.one_state[i as usize] = p8 as u8;
        }

        for i in 1..255 {
            let j = 256 - i;
            if !(0..256).contains(&j) {
                continue;
            }
            self.zero_state[i as usize] = (256 - self.one_state[j as usize] as i32) as u8;
        }
    }

    /// `ff_rac_terminate(c, version)`; returns the number of bytes
    /// written.
    pub fn rac_terminate(&mut self, version: i32) -> i32 {
        if version == 1 {
            let mut state = 129u8;
            self.put_rac(&mut state, 0);
        }
        self.range = 0xFF;
        self.low = self.low.wrapping_add(0xFF);
        self.renorm_encoder();
        self.range = 0xFF;
        self.renorm_encoder();
        self.written()
    }
}

/// Free-function form of [`RangeCoder::build_rac_states`].
pub fn ff_build_rac_states(c: &mut RangeCoder, factor: i32, max_p: i32) {
    c.build_rac_states(factor, max_p);
}

/// Free-function form of [`RangeCoder::rac_terminate`].
pub fn ff_rac_terminate(c: &mut RangeCoder, version: i32) -> i32 {
    c.rac_terminate(version)
}

/// Free-function form of [`RangeCoder::renorm_encoder`].
pub fn renorm_encoder(c: &mut RangeCoder) {
    c.renorm_encoder();
}

/// Free-function form of [`RangeCoder::get_rac_count`].
pub fn get_rac_count(c: &RangeCoder) -> i32 {
    c.get_rac_count()
}

/// Free-function form of [`RangeCoder::put_rac`].
pub fn put_rac(c: &mut RangeCoder, state: &mut u8, bit: i32) {
    c.put_rac(state, bit);
}

/// Free-function form of [`RangeCoder::refill`].
pub fn refill(c: &mut RangeCoder) {
    c.refill();
}

/// Free-function form of [`RangeCoder::get_rac`].
pub fn get_rac(c: &mut RangeCoder, state: &mut u8) -> i32 {
    c.get_rac(state)
}

/// `av_log2` for the range-coder (floor of log2, 0 for 0).
#[inline]
fn av_log2(v: i32) -> i32 {
    let v = v as u32;
    if v == 0 {
        0
    } else {
        31 - v.leading_zeros() as i32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Golden data generated by compiling release/9.1 rangecoder.c
    // (gcc, Windows x86_64) with this exact driver:
    //   ff_build_rac_states(&c, (int)(0.05 * (1LL << 32)), 256 - 8);
    //   256 states all 128; x = 0x12345678;
    //   for (i = 0; i < 2000; i++) {
    //       x = x * 1103515245u + 12345u;
    //       put_rac(&c, &states[(x >> 8) & 0xFF], (x >> 16) & 1);
    //   }
    //   n = ff_rac_terminate(&c, version);
    // then decoding the same stream with a fresh decoder.
    const GOLDEN_ZERO_STATE: &str = "00000000000000000808090a0b0c0d0e0f101112131415161618191a1b1b1d1d1e1f20212224242526272829292b2c2d2e2f2f303132333436363738393a3b3c3d3e3e40414242434445464748494a4b4c4d4e4f50515253545555565758595a5b5c5d5e5f60616263646566676868696a6b6c6d6e6f707172737475767778797a7b7b7c7d7e7f808182838485868788898a8b8c8d8e8e8f909192939495969798999a9b9c9d9e9fa0a1a2a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdbdcdddedfe0e1e2e3e4e5e6e7e8e9eaebec00000000000000";
    const GOLDEN_ONE_STATE: &str = "00000000000000001415161718191a1b1c1d1e1f20212223242525262728292a2b2c2d2e2f30313233343536373838393a3b3c3d3e3f404142434445464748494a4b4b4c4d4e4f505152535455565758595a5b5c5d5e5e5f606162636465666768696a6b6c6d6e6f70717272737475767778797a7b7c7d7e7f80818283848585868788898a8b8c8d8e8f90919293949596979898999a9b9c9d9e9fa0a1a2a3a4a5a6a7a8a9aaababacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebebfc0c2c2c3c4c5c6c7c8c9cacacccdcecfd0d1d1d2d3d4d5d7d7d8d9dadbdcdcdedfe0e1e2e3e3e5e5e6e7e8eaeaebecedeeeff0f1f2f3f4f5f6f7f8f800000000000000";
    const GOLDEN_ENC: &str = "e63327b61b698817e7a6b947ad92e930a485ce9a72b4c8497275cc7d0c76e4c5a07b7b4a5305397223a17f0c3cd59e747dfd3dff427287dd4551e8eee9a8893dd61d12ad3b9e471e2b293696db61b02cf53d2c45145837b5e520b977cd6508ba20900d9ae75183d9b138c317ff38bf28871fd10264eaa369791e773a4e31555f0a8623127d0d4133a9212d6f1f6cd297d67a419924933427009a5d900f5289846650748da2e2c5442549676d5b39bcdc6a224af320aa307360a0ef3716bd015603fce3797765e48884d29932add49d934b01c49311d38349c390e6436fcba0a431144ceadd567be8334e06772dc57290b27ff6fb33734b9253930ca8";

    fn from_hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    fn run(version: i32) {
        let mut c = RangeCoder::new_encoder(Vec::new());
        c.build_rac_states((0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
        assert_eq!(c.zero_state.to_vec(), from_hex(GOLDEN_ZERO_STATE));
        assert_eq!(c.one_state.to_vec(), from_hex(GOLDEN_ONE_STATE));

        let mut states = [128u8; 256];
        let mut x: u32 = 0x1234_5678;
        for _ in 0..2000 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let idx = ((x >> 8) & 0xFF) as usize;
            c.put_rac(&mut states[idx], ((x >> 16) & 1) as i32);
        }
        let n = c.rac_terminate(version);
        assert_eq!(n, 252);
        assert_eq!(c.output().to_vec(), from_hex(GOLDEN_ENC));

        // Decode round-trip from the same bytes.
        let mut d = RangeCoder::new_decoder(c.output());
        d.build_rac_states((0.05 * (1i64 << 32) as f64) as i32, 256 - 8);
        let mut states = [128u8; 256];
        let mut x: u32 = 0x1234_5678;
        for i in 0..2000 {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            let idx = ((x >> 8) & 0xFF) as usize;
            let bit = d.get_rac(&mut states[idx]);
            assert_eq!(bit, ((x >> 16) & 1) as i32, "bit {i}");
        }
        assert_eq!(d.overread, 1);
    }

    #[test]
    fn rangecoder_golden_version0() {
        run(0);
    }

    #[test]
    fn rangecoder_golden_version1() {
        run(1);
    }

    #[test]
    fn rangecoder_roundtrip_stress() {
        // Port of libavcodec/tests/rangecoder.c. The C test seeds
        // libavutil's LFG with 1; the exact random values only matter
        // for coverage, so a deterministic LCG stands in here (the
        // golden test above anchors exact C output).
        const SIZE: usize = 1240;
        let mut seed: u32 = 1;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed
        };

        for version in 0..2 {
            for pass in 0..1024 {
                let mut enc = RangeCoder::new_encoder(Vec::new());
                enc.build_rac_states((1i64 << 32) as i32 / 20, 128 + 64 + 32 + 16);
                let mut state = [128u8; 10];

                let r: Vec<u8> = (0..SIZE).map(|_| (next() % 7) as u8).collect();
                for &v in &r {
                    enc.put_rac(&mut state[0], (v & 1) as i32);
                }
                let actual_length = enc.rac_terminate(version);
                assert!(actual_length as usize <= SIZE);

                let mut data = vec![0u8; SIZE];
                data[..enc.output().len()].copy_from_slice(enc.output());
                let dec_len = if version == 1 {
                    SIZE
                } else {
                    actual_length as usize
                };
                let mut c = RangeCoder::new_decoder(&data[..dec_len]);
                c.build_rac_states((1i64 << 32) as i32 / 20, 128 + 64 + 32 + 16);
                let mut state = [128u8; 10];
                for (i, &v) in r.iter().enumerate() {
                    assert_eq!(
                        c.get_rac(&mut state[0]),
                        (v & 1) as i32,
                        "rac failure at {i} pass {pass} version {version}"
                    );
                }

                // rac_check_termination
                if version == 1 {
                    let mut tmp = c.clone();
                    let mut st = 129u8;
                    c.get_rac(&mut st);
                    if c.bytestream == tmp.bytestream && c.bytestream > c.bytestream_start {
                        tmp.bytestream -= 1;
                        tmp.low = tmp.low.wrapping_sub(tmp.buffer[tmp.bytestream] as i32);
                    }
                    tmp.bytestream_end = tmp.bytestream;
                    let mut st = 129u8;
                    assert_eq!(tmp.get_rac(&mut st), 0, "termination pass {pass}");
                } else {
                    assert_eq!(c.bytestream_end, c.bytestream, "termination pass {pass}");
                }
                assert_eq!(
                    c.bytestream as i32 - c.bytestream_start as i32 - actual_length,
                    version,
                    "pass {pass}"
                );
            }
        }
    }

    #[test]
    fn rac_count_and_decoder_init() {
        let mut c = RangeCoder::new_encoder(vec![0u8; 16]);
        c.build_rac_states(1 << 28, 248);
        let before = c.get_rac_count();
        let mut state = 128u8;
        c.put_rac(&mut state, 1);
        c.put_rac(&mut state, 0);
        assert!(c.get_rac_count() >= before);
        // Decoder init with a short buffer must not panic.
        let d = RangeCoder::new_decoder(&[]);
        assert_eq!(d.low, 0);
        let d = RangeCoder::new_decoder(&[0xFF, 0xFF, 0x12]);
        assert_eq!(d.low, 0xFF00);
    }
}
