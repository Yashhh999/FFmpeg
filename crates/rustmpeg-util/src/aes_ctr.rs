//! `libavutil/aes_ctr.c` (release/9.1) port: AES in counter mode.
//!
//! `AVAESCTR` mirrors the C context (opaque in the header): the 16-byte
//! counter, the encrypted counter block, the offset inside it and the AES
//! key schedule. The struct is owned by value, so C's `av_aes_ctr_free()`
//! is simply the Rust drop.
//!
//! API mapping vs the C header:
//! * `av_aes_ctr_alloc()` returns `Option<AVAESCTR>`: the C `av_mallocz()`
//!   fails when the process-wide `av_max_alloc` limit is smaller than the
//!   context (the C context size is not part of the ABI, so the Rust
//!   `size_of::<AVAESCTR>()` is the modelled allocation size).
//! * `av_aes_ctr_crypt()` takes `dst`/`src` slices; the C `dst == src` case
//!   is [`av_aes_ctr_crypt_inplace`] (safe Rust cannot alias the slices).
//!   `count` is clamped to the shorter of `dst`/`src` (C trusts the caller).
//! * `av_aes_ctr_get_iv()` returns a reference to the 16-byte counter.
//! * `av_aes_ctr_set_random_iv()` needs `av_get_random_seed()` from
//!   `random_seed.c` (not ported in this crate); a private non-reproducible
//!   stand-in (clock/pid mix) fills the 8-byte IV, exactly like the other
//!   crates document for the same upstream call.

use crate::aes::{av_aes_crypt, av_aes_init, AVAES};
use crate::mem::av_max_alloc_get;

/// `AES_CTR_KEY_SIZE` (aes_ctr.h).
pub const AES_CTR_KEY_SIZE: usize = 16;
/// `AES_CTR_IV_SIZE` (aes_ctr.h).
pub const AES_CTR_IV_SIZE: usize = 8;

/// `AES_BLOCK_SIZE` (aes_ctr.c).
const AES_BLOCK_SIZE: usize = 16;

/// `struct AVAESCTR` (aes_ctr.c).
#[derive(Debug, Clone)]
pub struct AVAESCTR {
    /// `counter[16]`.
    counter: [u8; AES_BLOCK_SIZE],
    /// `encrypted_counter[16]`.
    encrypted_counter: [u8; AES_BLOCK_SIZE],
    /// `block_offset`.
    block_offset: usize,
    /// `aes`.
    aes: AVAES,
}

impl Default for AVAESCTR {
    /// The value `av_mallocz(sizeof(struct AVAESCTR))` returns.
    fn default() -> Self {
        Self {
            counter: [0; AES_BLOCK_SIZE],
            encrypted_counter: [0; AES_BLOCK_SIZE],
            block_offset: 0,
            aes: AVAES::default(),
        }
    }
}

/// `av_aes_ctr_alloc()`: a zeroed context, or `None` when the modelled
/// `av_mallocz()` fails (`av_max_alloc` limit).
#[must_use]
pub fn av_aes_ctr_alloc() -> Option<AVAESCTR> {
    if av_max_alloc_get() < core::mem::size_of::<AVAESCTR>() {
        return None;
    }
    Some(AVAESCTR::default())
}

/// `av_aes_ctr_init()`: expand the 128-bit `key`, clear the counter.
/// Always returns 0 (the C function ignores the AES init result, which is 0
/// for a 128-bit key).
pub fn av_aes_ctr_init(a: &mut AVAESCTR, key: &[u8]) -> i32 {
    av_aes_init(&mut a.aes, key, 128, 0);

    a.counter = [0; AES_BLOCK_SIZE];
    a.block_offset = 0;

    0
}

/// `av_aes_ctr_set_iv()`: set the 8-byte IV, zero the counter half.
pub fn av_aes_ctr_set_iv(a: &mut AVAESCTR, iv: &[u8]) {
    a.counter[..AES_CTR_IV_SIZE].copy_from_slice(&iv[..AES_CTR_IV_SIZE]);
    a.counter[AES_CTR_IV_SIZE..].fill(0);
    a.block_offset = 0;
}

/// `av_aes_ctr_set_full_iv()`: set all 16 counter bytes.
pub fn av_aes_ctr_set_full_iv(a: &mut AVAESCTR, iv: &[u8]) {
    a.counter.copy_from_slice(&iv[..AES_BLOCK_SIZE]);
    a.block_offset = 0;
}

/// `av_aes_ctr_get_iv()`: the current counter.
#[must_use]
pub fn av_aes_ctr_get_iv(a: &AVAESCTR) -> &[u8; AES_BLOCK_SIZE] {
    &a.counter
}

/// Non-reproducible stand-in for `av_get_random_seed()` (upstream mixes the
/// clock, pid and other entropy sources; the exact value is never
/// reproducible).
fn av_get_random_seed() -> u32 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut x = now ^ (u64::from(std::process::id()) << 32);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x >> 16) as u32
}

/// `av_aes_ctr_set_random_iv()`: fill the 8-byte IV with random seeds.
pub fn av_aes_ctr_set_random_iv(a: &mut AVAESCTR) {
    let iv = [av_get_random_seed(), av_get_random_seed()];
    // C casts the uint32_t array to uint8_t*: native endianness.
    let mut bytes = [0u8; AES_CTR_IV_SIZE];
    bytes[..4].copy_from_slice(&iv[0].to_ne_bytes());
    bytes[4..].copy_from_slice(&iv[1].to_ne_bytes());
    av_aes_ctr_set_iv(a, &bytes);
}

/// `av_aes_ctr_increment_be64()`.
fn av_aes_ctr_increment_be64(counter: &mut [u8]) {
    let mut c = u64::from_be_bytes(counter[..8].try_into().expect("8 bytes"));
    c = c.wrapping_add(1);
    counter[..8].copy_from_slice(&c.to_be_bytes());
}

/// `av_aes_ctr_increment_iv()`: increment the top 64 bits, reset the rest.
pub fn av_aes_ctr_increment_iv(a: &mut AVAESCTR) {
    av_aes_ctr_increment_be64(&mut a.counter);
    a.counter[AES_CTR_IV_SIZE..].fill(0);
    a.block_offset = 0;
}

/// `av_aes_ctr_crypt()`: XOR `count` bytes of `src` with the AES-CTR
/// keystream into `dst`. `dst` and `src` may be different slices; use
/// [`av_aes_ctr_crypt_inplace`] for the C `dst == src` case.
pub fn av_aes_ctr_crypt(a: &mut AVAESCTR, dst: &mut [u8], src: &[u8], count: usize) {
    let count = count.min(dst.len()).min(src.len());
    let mut pos = 0usize;

    if a.block_offset != 0 && count > 0 {
        let left = count.min(AES_BLOCK_SIZE - a.block_offset);
        for len in 0..left {
            dst[len] = src[len] ^ a.encrypted_counter[a.block_offset];
            a.block_offset += 1;
        }
        a.block_offset &= AES_BLOCK_SIZE - 1;
        pos += left;
    }

    let mut remaining = count - pos;
    while remaining >= AES_BLOCK_SIZE {
        av_aes_crypt(
            &mut a.aes,
            &mut a.encrypted_counter,
            &a.counter,
            1,
            None,
            false,
        );
        av_aes_ctr_increment_be64(&mut a.counter[8..]);
        for len in 0..AES_BLOCK_SIZE {
            dst[pos + len] = src[pos + len] ^ a.encrypted_counter[len];
        }
        pos += AES_BLOCK_SIZE;
        remaining -= AES_BLOCK_SIZE;
    }

    if remaining > 0 {
        av_aes_crypt(
            &mut a.aes,
            &mut a.encrypted_counter,
            &a.counter,
            1,
            None,
            false,
        );
        av_aes_ctr_increment_be64(&mut a.counter[8..]);
        for len in 0..remaining {
            dst[pos + len] = src[pos + len] ^ a.encrypted_counter[a.block_offset];
            a.block_offset += 1;
        }
    }
}

/// In-place form of [`av_aes_ctr_crypt`] (C allows `dst == src`).
pub fn av_aes_ctr_crypt_inplace(a: &mut AVAESCTR, buf: &mut [u8], count: usize) {
    let count = count.min(buf.len());
    let src = buf[..count].to_vec();
    av_aes_ctr_crypt(a, &mut buf[..count], &src, count);
}
