//! `libavutil/des.c` (release/9.1) port: DES and triple-DES.
//!
//! The default (non `CONFIG_SMALL`) build is ported literally: the
//! precomputed `S_boxes_P_shuffle` table is indexed exactly like upstream.
//! `AV_RB64`/`AV_WB64` map to [`crate::intreadwrite`]; the C code's 8-byte
//! alignment requirement disappears in Rust.
//!
//! API mapping vs the C header:
//! * `AVDES *av_des_alloc()` → [`av_des_alloc`] returning `AVDES` by value
//!   (C returns a zeroed heap struct that can be NULL).
//! * `av_des_crypt(d, dst, src, count, iv, decrypt)` → slices; `src = None`
//!   is the C `NULL` source (zero input blocks). The C function allows
//!   `dst == src`; Rust cannot alias `&mut` and `&`, so
//!   [`av_des_crypt_inplace`] is provided for that case.
//! * `av_des_mac` writes the running CBC-MAC into `dst[..8]` on every block,
//!   exactly like C (which passes a non-NULL zero IV and `mac = 1`).

use crate::error::averror;
use crate::intreadwrite::{av_rb64, av_wb64};

const EINVAL: i32 = averror(22);

/// `AVDES` (libavutil/des.h): round keys for up to three DES keys and the
/// triple-DES flag (C `int triple_des`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVDES {
    pub round_keys: [[u64; 16]; 3],
    pub triple_des: bool,
}

/// `av_des_alloc()`: C returns a zeroed heap context or NULL; the Rust
/// context is a plain value.
#[must_use]
pub fn av_des_alloc() -> AVDES {
    AVDES::default()
}

/// `shuffle()`: gather bits `shuffle[i]` of `input` into bit
/// `shuffle_len - 1 - i` of the result (`res += res + bit`).
fn shuffle(input: u64, table: &[u8]) -> u64 {
    let mut res = 0u64;
    for &idx in table {
        res = (res << 1) | ((input >> idx) & 1);
    }
    res
}

/// `shuffle_inv()`: scatter the low `table.len()` bits of `input` back to
/// positions `table[i]` (iterating the table backwards).
fn shuffle_inv(input: u64, table: &[u8]) -> u64 {
    let mut res = 0u64;
    let mut input = input;
    for &idx in table.iter().rev() {
        res |= (input & 1) << idx;
        input >>= 1;
    }
    res
}

/// `f_func()` of des.c: E-expansion folded into the S-box/P-shuffle tables.
fn f_func(r: u32, mut k: u64) -> u32 {
    let mut out = 0u32;
    // rotate to get the first part of the E-shuffle in the lowest 6 bits
    let mut r = r.rotate_left(1);
    for i in (0..8).rev() {
        let tmp = (r ^ (k as u32)) & 0x3f;
        out |= S_BOXES_P_SHUFFLE[i][tmp as usize];
        // next 6 bits of E-shuffle and round key k into the lowest bits
        r = r.rotate_right(4);
        k >>= 6;
    }
    out
}

/// `key_shift_left()`: rotate the two 28-bit halves of the key by one bit.
fn key_shift_left(cdn: u64) -> u64 {
    let carries = (cdn >> 27) & 0x1000_0001;
    let mut cdn = cdn << 1;
    cdn &= !0x1000_0001u64;
    cdn | carries
}

/// `gen_roundkeys()`: discard parity bits (PC-1) and produce 16 round keys.
fn gen_roundkeys(k: &mut [u64; 16], key: u64) {
    let mut cdn = shuffle(key, &PC1_SHUFFLE);
    for (i, slot) in k.iter_mut().enumerate() {
        cdn = key_shift_left(cdn);
        if i > 1 && i != 8 && i != 15 {
            cdn = key_shift_left(cdn);
        }
        *slot = shuffle(cdn, &PC2_SHUFFLE);
    }
}

/// `des_encdec()`: one 64-bit block through the Feistel network.
fn des_encdec(input: u64, k: &[u64; 16], decrypt: bool) -> u64 {
    // used to apply round keys in reverse order for decryption
    let base = if decrypt { 15 } else { 0 };
    let mut input = shuffle(input, &IP_SHUFFLE);
    for i in 0..16 {
        let f_res = f_func(input as u32, k[base ^ i]);
        input = input.rotate_left(32);
        input ^= f_res as u64;
    }
    input = input.rotate_left(32);
    shuffle_inv(input, &IP_SHUFFLE)
}

/// `av_des_init()`: `key_bits` must be 64 or 192 (`key.len()` at least
/// `key_bits / 8`). `decrypt` is unused upstream (`av_unused`) and kept for
/// signature fidelity.
pub fn av_des_init(d: &mut AVDES, key: &[u8], key_bits: i32, decrypt: i32) -> i32 {
    let _ = decrypt;
    if key_bits != 64 && key_bits != 192 {
        return EINVAL;
    }
    d.triple_des = key_bits > 64;
    gen_roundkeys(&mut d.round_keys[0], av_rb64(key));
    if d.triple_des {
        gen_roundkeys(&mut d.round_keys[1], av_rb64(&key[8..]));
        gen_roundkeys(&mut d.round_keys[2], av_rb64(&key[16..]));
    }
    0
}

/// One block of `av_des_crypt_mac()`: returns the output block and updates
/// `iv_val` exactly like the C loop body.
fn des_crypt_block(d: &AVDES, src_val: u64, iv_val: &mut u64, has_iv: bool, decrypt: bool) -> u64 {
    if decrypt {
        let tmp = src_val;
        let mut v = src_val;
        if d.triple_des {
            v = des_encdec(v, &d.round_keys[2], true);
            v = des_encdec(v, &d.round_keys[1], false);
        }
        let dst_val = des_encdec(v, &d.round_keys[0], true) ^ *iv_val;
        *iv_val = if has_iv { tmp } else { 0 };
        dst_val
    } else {
        let mut dst_val = des_encdec(src_val ^ *iv_val, &d.round_keys[0], false);
        if d.triple_des {
            dst_val = des_encdec(dst_val, &d.round_keys[1], true);
            dst_val = des_encdec(dst_val, &d.round_keys[2], false);
        }
        *iv_val = if has_iv { dst_val } else { 0 };
        dst_val
    }
}

/// `av_des_crypt()`: encrypt/decrypt `count` 8-byte blocks. `src = None`
/// behaves like the C NULL source (zero input blocks). `iv` is updated in
/// place when present (CBC); `None` selects ECB.
pub fn av_des_crypt(
    d: &AVDES,
    dst: &mut [u8],
    src: Option<&[u8]>,
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let has_iv = iv.is_some();
    let mut iv_val = iv.as_deref().map(av_rb64).unwrap_or(0);
    for i in 0..count {
        let src_val = src.map(|s| av_rb64(&s[8 * i..])).unwrap_or(0);
        let dst_val = des_crypt_block(d, src_val, &mut iv_val, has_iv, decrypt);
        av_wb64(&mut dst[8 * i..], dst_val);
    }
    if let Some(iv) = iv {
        av_wb64(iv, iv_val);
    }
}

/// In-place form of [`av_des_crypt`] (C allows `dst == src`). The source
/// block is read before the destination block is written, exactly like the
/// C loop.
pub fn av_des_crypt_inplace(
    d: &AVDES,
    buf: &mut [u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let has_iv = iv.is_some();
    let mut iv_val = iv.as_deref().map(av_rb64).unwrap_or(0);
    for i in 0..count {
        let src_val = av_rb64(&buf[8 * i..]);
        let dst_val = des_crypt_block(d, src_val, &mut iv_val, has_iv, decrypt);
        av_wb64(&mut buf[8 * i..], dst_val);
    }
    if let Some(iv) = iv {
        av_wb64(iv, iv_val);
    }
}

/// `av_des_mac()`: CBC-MAC over `count` blocks. The running MAC is written
/// to `dst[..8]` after every block (upstream never advances `dst` for MACs,
/// so the final value is the last block's result).
pub fn av_des_mac(d: &AVDES, dst: &mut [u8], src: Option<&[u8]>, count: usize) {
    // C: av_des_crypt_mac(d, dst, src, count, (uint8_t[8]) { 0 }, 0, 1)
    let mut iv_val = 0u64;
    for i in 0..count {
        let src_val = src.map(|s| av_rb64(&s[8 * i..])).unwrap_or(0);
        let dst_val = des_crypt_block(d, src_val, &mut iv_val, true, false);
        av_wb64(dst, dst_val);
    }
}

// The permutation tables below are the C initialisers with `T(a, ...)`
// expanded: `64 - a` (IP/PC1), `56 - a` (PC2).

static IP_SHUFFLE: [u8; 64] = [
    6, 14, 22, 30, 38, 46, 54, 62, 4, 12, 20, 28, 36, 44, 52, 60, 2, 10, 18, 26, 34, 42, 50, 58, 0,
    8, 16, 24, 32, 40, 48, 56, 7, 15, 23, 31, 39, 47, 55, 63, 5, 13, 21, 29, 37, 45, 53, 61, 3, 11,
    19, 27, 35, 43, 51, 59, 1, 9, 17, 25, 33, 41, 49, 57,
];

static PC1_SHUFFLE: [u8; 56] = [
    7, 15, 23, 31, 39, 47, 55, 63, 6, 14, 22, 30, 38, 46, 54, 62, 5, 13, 21, 29, 37, 45, 53, 61, 4,
    12, 20, 28, 1, 9, 17, 25, 33, 41, 49, 57, 2, 10, 18, 26, 34, 42, 50, 58, 3, 11, 19, 27, 35, 43,
    51, 59, 36, 44, 52, 60,
];

static PC2_SHUFFLE: [u8; 48] = [
    42, 39, 45, 32, 55, 51, 53, 28, 41, 50, 35, 46, 33, 37, 44, 52, 30, 48, 40, 49, 29, 36, 43, 54,
    15, 4, 25, 19, 9, 1, 26, 16, 5, 11, 23, 8, 12, 7, 17, 0, 22, 3, 10, 14, 6, 20, 27, 24,
];

/// S-box + P-shuffle combined table (des.c, non-CONFIG_SMALL build).
static S_BOXES_P_SHUFFLE: [[u32; 64]; 8] = [
    [
        0x00808200, 0x00000000, 0x00008000, 0x00808202, 0x00808002, 0x00008202, 0x00000002,
        0x00008000, 0x00000200, 0x00808200, 0x00808202, 0x00000200, 0x00800202, 0x00808002,
        0x00800000, 0x00000002, 0x00000202, 0x00800200, 0x00800200, 0x00008200, 0x00008200,
        0x00808000, 0x00808000, 0x00800202, 0x00008002, 0x00800002, 0x00800002, 0x00008002,
        0x00000000, 0x00000202, 0x00008202, 0x00800000, 0x00008000, 0x00808202, 0x00000002,
        0x00808000, 0x00808200, 0x00800000, 0x00800000, 0x00000200, 0x00808002, 0x00008000,
        0x00008200, 0x00800002, 0x00000200, 0x00000002, 0x00800202, 0x00008202, 0x00808202,
        0x00008002, 0x00808000, 0x00800202, 0x00800002, 0x00000202, 0x00008202, 0x00808200,
        0x00000202, 0x00800200, 0x00800200, 0x00000000, 0x00008002, 0x00008200, 0x00000000,
        0x00808002,
    ],
    [
        0x40084010, 0x40004000, 0x00004000, 0x00084010, 0x00080000, 0x00000010, 0x40080010,
        0x40004010, 0x40000010, 0x40084010, 0x40084000, 0x40000000, 0x40004000, 0x00080000,
        0x00000010, 0x40080010, 0x00084000, 0x00080010, 0x40004010, 0x00000000, 0x40000000,
        0x00004000, 0x00084010, 0x40080000, 0x00080010, 0x40000010, 0x00000000, 0x00084000,
        0x00004010, 0x40084000, 0x40080000, 0x00004010, 0x00000000, 0x00084010, 0x40080010,
        0x00080000, 0x40004010, 0x40080000, 0x40084000, 0x00004000, 0x40080000, 0x40004000,
        0x00000010, 0x40084010, 0x00084010, 0x00000010, 0x00004000, 0x40000000, 0x00004010,
        0x40084000, 0x00080000, 0x40000010, 0x00080010, 0x40004010, 0x40000010, 0x00080010,
        0x00084000, 0x00000000, 0x40004000, 0x00004010, 0x40000000, 0x40080010, 0x40084010,
        0x00084000,
    ],
    [
        0x00000104, 0x04010100, 0x00000000, 0x04010004, 0x04000100, 0x00000000, 0x00010104,
        0x04000100, 0x00010004, 0x04000004, 0x04000004, 0x00010000, 0x04010104, 0x00010004,
        0x04010000, 0x00000104, 0x04000000, 0x00000004, 0x04010100, 0x00000100, 0x00010100,
        0x04010000, 0x04010004, 0x00010104, 0x04000104, 0x00010100, 0x00010000, 0x04000104,
        0x00000004, 0x04010104, 0x00000100, 0x04000000, 0x04010100, 0x04000000, 0x00010004,
        0x00000104, 0x00010000, 0x04010100, 0x04000100, 0x00000000, 0x00000100, 0x00010004,
        0x04010104, 0x04000100, 0x04000004, 0x00000100, 0x00000000, 0x04010004, 0x04000104,
        0x00010000, 0x04000000, 0x04010104, 0x00000004, 0x00010104, 0x00010100, 0x04000004,
        0x04010000, 0x04000104, 0x00000104, 0x04010000, 0x00010104, 0x00000004, 0x04010004,
        0x00010100,
    ],
    [
        0x80401000, 0x80001040, 0x80001040, 0x00000040, 0x00401040, 0x80400040, 0x80400000,
        0x80001000, 0x00000000, 0x00401000, 0x00401000, 0x80401040, 0x80000040, 0x00000000,
        0x00400040, 0x80400000, 0x80000000, 0x00001000, 0x00400000, 0x80401000, 0x00000040,
        0x00400000, 0x80001000, 0x00001040, 0x80400040, 0x80000000, 0x00001040, 0x00400040,
        0x00001000, 0x00401040, 0x80401040, 0x80000040, 0x00400040, 0x80400000, 0x00401000,
        0x80401040, 0x80000040, 0x00000000, 0x00000000, 0x00401000, 0x00001040, 0x00400040,
        0x80400040, 0x80000000, 0x80401000, 0x80001040, 0x80001040, 0x00000040, 0x80401040,
        0x80000040, 0x80000000, 0x00001000, 0x80400000, 0x80001000, 0x00401040, 0x80400040,
        0x80001000, 0x00001040, 0x00400000, 0x80401000, 0x00000040, 0x00400000, 0x00001000,
        0x00401040,
    ],
    [
        0x00000080, 0x01040080, 0x01040000, 0x21000080, 0x00040000, 0x00000080, 0x20000000,
        0x01040000, 0x20040080, 0x00040000, 0x01000080, 0x20040080, 0x21000080, 0x21040000,
        0x00040080, 0x20000000, 0x01000000, 0x20040000, 0x20040000, 0x00000000, 0x20000080,
        0x21040080, 0x21040080, 0x01000080, 0x21040000, 0x20000080, 0x00000000, 0x21000000,
        0x01040080, 0x01000000, 0x21000000, 0x00040080, 0x00040000, 0x21000080, 0x00000080,
        0x01000000, 0x20000000, 0x01040000, 0x21000080, 0x20040080, 0x01000080, 0x20000000,
        0x21040000, 0x01040080, 0x20040080, 0x00000080, 0x01000000, 0x21040000, 0x21040080,
        0x00040080, 0x21000000, 0x21040080, 0x01040000, 0x00000000, 0x20040000, 0x21000000,
        0x00040080, 0x01000080, 0x20000080, 0x00040000, 0x00000000, 0x20040000, 0x01040080,
        0x20000080,
    ],
    [
        0x10000008, 0x10200000, 0x00002000, 0x10202008, 0x10200000, 0x00000008, 0x10202008,
        0x00200000, 0x10002000, 0x00202008, 0x00200000, 0x10000008, 0x00200008, 0x10002000,
        0x10000000, 0x00002008, 0x00000000, 0x00200008, 0x10002008, 0x00002000, 0x00202000,
        0x10002008, 0x00000008, 0x10200008, 0x10200008, 0x00000000, 0x00202008, 0x10202000,
        0x00002008, 0x00202000, 0x10202000, 0x10000000, 0x10002000, 0x00000008, 0x10200008,
        0x00202000, 0x10202008, 0x00200000, 0x00002008, 0x10000008, 0x00200000, 0x10002000,
        0x10000000, 0x00002008, 0x10000008, 0x10202008, 0x00202000, 0x10200000, 0x00202008,
        0x10202000, 0x00000000, 0x10200008, 0x00000008, 0x00002000, 0x10200000, 0x00202008,
        0x00002000, 0x00200008, 0x10002008, 0x00000000, 0x10202000, 0x10000000, 0x00200008,
        0x10002008,
    ],
    [
        0x00100000, 0x02100001, 0x02000401, 0x00000000, 0x00000400, 0x02000401, 0x00100401,
        0x02100400, 0x02100401, 0x00100000, 0x00000000, 0x02000001, 0x00000001, 0x02000000,
        0x02100001, 0x00000401, 0x02000400, 0x00100401, 0x00100001, 0x02000400, 0x02000001,
        0x02100000, 0x02100400, 0x00100001, 0x02100000, 0x00000400, 0x00000401, 0x02100401,
        0x00100400, 0x00000001, 0x02000000, 0x00100400, 0x02000000, 0x00100400, 0x00100000,
        0x02000401, 0x02000401, 0x02100001, 0x02100001, 0x00000001, 0x00100001, 0x02000000,
        0x02000400, 0x00100000, 0x02100400, 0x00000401, 0x00100401, 0x02100400, 0x00000401,
        0x02000001, 0x02100401, 0x02100000, 0x00100400, 0x00000000, 0x00000001, 0x02100401,
        0x00000000, 0x00100401, 0x02100000, 0x00000400, 0x02000001, 0x02000400, 0x00000400,
        0x00100001,
    ],
    [
        0x08000820, 0x00000800, 0x00020000, 0x08020820, 0x08000000, 0x08000820, 0x00000020,
        0x08000000, 0x00020020, 0x08020000, 0x08020820, 0x00020800, 0x08020800, 0x00020820,
        0x00000800, 0x00000020, 0x08020000, 0x08000020, 0x08000800, 0x00000820, 0x00020800,
        0x00020020, 0x08020020, 0x08020800, 0x00000820, 0x00000000, 0x00000000, 0x08020020,
        0x08000020, 0x08000800, 0x00020820, 0x00020000, 0x00020820, 0x00020000, 0x08020800,
        0x00000800, 0x00000020, 0x08020020, 0x00000800, 0x00020820, 0x08000800, 0x00000020,
        0x08000020, 0x08020000, 0x08020020, 0x08000000, 0x00020000, 0x08000820, 0x00000000,
        0x08020820, 0x00020020, 0x08000020, 0x08020000, 0x08000800, 0x08000820, 0x00000000,
        0x08020820, 0x00020800, 0x00020800, 0x00000820, 0x00000820, 0x00020020, 0x08000000,
        0x08020800,
    ],
];
