//! `libavutil/rc4.c` (release/9.1) port: the RC4 stream cipher.
//!
//! `AVRC4` is the C context: the 256-byte permutation `state` plus the
//! `int x, y` indices. The C code keeps `x`/`y` in `uint8_t` locals inside
//! `av_rc4_crypt()` and stores them back into the `int` fields, so the
//! arithmetic here is `u8` wrapping arithmetic and the fields are `i32`.
//!
//! API mapping vs the C header: `av_rc4_alloc()` returns the context by
//! value; [`av_rc4_crypt`] takes `src: Option<&[u8]>` (`None` is the C
//! `src == NULL` keystream generation) and [`av_rc4_crypt_inplace`] covers
//! the C `dst == src` case. `iv`/`decrypt` are accepted for signature parity
//! and ignored, as in C.
//!
//! Trap: C reads `key[j]` where `j` cycles over `key_bits >> 3` bytes; a
//! `key_bits` of 0 (or a short key) is out-of-bounds in C and panics here.
//! Pass `key.len() >= key_bits / 8` with a non-negative `key_bits`.

use crate::error::averror;

/// `AVRC4` (rc4.h): the permutation and the two running indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVRC4 {
    /// `state[256]`: the RC4 permutation.
    pub state: [u8; 256],
    /// `x`: first index (0..=255, stored as in C).
    pub x: i32,
    /// `y`: second index (0..=255, stored as in C).
    pub y: i32,
}

impl Default for AVRC4 {
    fn default() -> Self {
        Self {
            state: [0u8; 256],
            x: 0,
            y: 0,
        }
    }
}

/// `av_rc4_alloc()`: C returns a zeroed heap context or NULL.
#[must_use]
pub fn av_rc4_alloc() -> AVRC4 {
    AVRC4::default()
}

/// `av_rc4_init()`: key schedule; `key_bits` must be a multiple of 8.
/// `decrypt` has no effect, as in C.
pub fn av_rc4_init(r: &mut AVRC4, key: &[u8], key_bits: i32, _decrypt: bool) -> i32 {
    if key_bits & 7 != 0 {
        return averror(22);
    }
    let keylen = (key_bits >> 3) as usize;
    for i in 0..256 {
        r.state[i] = i as u8;
    }
    let mut y: u8 = 0;
    let mut j: usize = 0;
    for i in 0..256 {
        if j == keylen {
            j = 0;
        }
        y = y.wrapping_add(r.state[i]).wrapping_add(key[j]);
        r.state.swap(i, y as usize);
        j += 1;
    }
    r.x = 1;
    r.y = r.state[1] as i32;
    0
}

/// `av_rc4_crypt()`: process `count` bytes. `src = None` emits the raw
/// keystream (C `src == NULL`); `iv` and `decrypt` are unused, as in C.
pub fn av_rc4_crypt(
    r: &mut AVRC4,
    dst: &mut [u8],
    src: Option<&[u8]>,
    count: usize,
    _iv: Option<&mut [u8]>,
    _decrypt: bool,
) {
    let mut x = r.x as u8;
    let mut y = r.y as u8;
    for i in 0..count {
        let sum = r.state[x as usize].wrapping_add(r.state[y as usize]);
        r.state.swap(x as usize, y as usize);
        let ks = r.state[sum as usize];
        dst[i] = match src {
            Some(s) => s[i] ^ ks,
            None => ks,
        };
        x = x.wrapping_add(1);
        y = y.wrapping_add(r.state[x as usize]);
    }
    r.x = x as i32;
    r.y = y as i32;
}

/// In-place form of [`av_rc4_crypt`] (C allows `dst == src`).
pub fn av_rc4_crypt_inplace(r: &mut AVRC4, buf: &mut [u8], count: usize) {
    let src = buf[..count].to_vec();
    av_rc4_crypt(r, &mut buf[..count], Some(&src), count, None, false);
}
