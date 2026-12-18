//! `libavutil/tea.c` (release/9.1) port: the 32-bit TEA block cipher.
//!
//! `AVTEA` is the C context (`key[16]` of which only the first four words are
//! used, plus the round count). Every add/sub/shift is C unsigned arithmetic
//! and is written with `wrapping_*` here. `AV_RB32`/`AV_WB32` map to
//! [`crate::intreadwrite`].
//!
//! API mapping vs the C header: `av_tea_alloc()` returns the context by
//! value (C returns a zeroed heap struct or NULL); `av_tea_crypt()` takes
//! slices. The C function allows `dst == src`, so
//! [`av_tea_crypt_inplace`] is provided for that case.

use crate::intreadwrite::{av_rb32, av_wb32};

/// TEA round delta (`0x9E3779B9`, the golden ratio).
pub const TEA_DELTA: u32 = 0x9E37_79B9;

/// `AVTEA` (tea.c): round key words and the configured round count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVTEA {
    pub key: [u32; 16],
    pub rounds: i32,
}

impl Default for AVTEA {
    fn default() -> Self {
        Self {
            key: [0; 16],
            rounds: 0,
        }
    }
}

/// `av_tea_alloc()`: C returns a zeroed heap context or NULL.
#[must_use]
pub fn av_tea_alloc() -> AVTEA {
    AVTEA::default()
}

/// `av_tea_init()`: load the 16-byte big-endian key and the round count.
pub fn av_tea_init(ctx: &mut AVTEA, key: &[u8], rounds: i32) {
    for i in 0..4 {
        ctx.key[i] = av_rb32(&key[i << 2..]);
    }
    ctx.rounds = rounds;
}

/// `tea_crypt_ecb()`: one 8-byte block. `iv` is the C CBC pointer: on
/// decrypt it is XORed into the plaintext and replaced by the ciphertext.
fn tea_crypt_ecb(
    ctx: &AVTEA,
    dst: &mut [u8],
    src: &[u8],
    decrypt: bool,
    iv: Option<&mut [u8]>,
) {
    let rounds = ctx.rounds;
    let k0 = ctx.key[0];
    let k1 = ctx.key[1];
    let k2 = ctx.key[2];
    let k3 = ctx.key[3];

    let mut v0 = av_rb32(src);
    let mut v1 = av_rb32(&src[4..]);

    if decrypt {
        let mut sum = TEA_DELTA.wrapping_mul((rounds / 2) as u32);
        for _ in 0..rounds / 2 {
            v1 = v1.wrapping_sub(
                ((v0 << 4).wrapping_add(k2)) ^ v0.wrapping_add(sum) ^ ((v0 >> 5).wrapping_add(k3)),
            );
            v0 = v0.wrapping_sub(
                ((v1 << 4).wrapping_add(k0)) ^ v1.wrapping_add(sum) ^ ((v1 >> 5).wrapping_add(k1)),
            );
            sum = sum.wrapping_sub(TEA_DELTA);
        }
        if let Some(iv) = iv {
            v0 ^= av_rb32(iv);
            v1 ^= av_rb32(&iv[4..]);
            iv[..8].copy_from_slice(&src[..8]);
        }
    } else {
        let mut sum = 0u32;
        for _ in 0..rounds / 2 {
            sum = sum.wrapping_add(TEA_DELTA);
            v0 = v0.wrapping_add(
                ((v1 << 4).wrapping_add(k0)) ^ v1.wrapping_add(sum) ^ ((v1 >> 5).wrapping_add(k1)),
            );
            v1 = v1.wrapping_add(
                ((v0 << 4).wrapping_add(k2)) ^ v0.wrapping_add(sum) ^ ((v0 >> 5).wrapping_add(k3)),
            );
        }
    }

    av_wb32(dst, v0);
    av_wb32(&mut dst[4..], v1);
}

/// `av_tea_crypt()`: process `count` 8-byte blocks; `iv` selects CBC and is
/// updated in place, `None` selects ECB.
pub fn av_tea_crypt(
    ctx: &AVTEA,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    mut iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    if decrypt {
        for i in 0..count {
            tea_crypt_ecb(
                ctx,
                &mut dst[8 * i..],
                &src[8 * i..],
                true,
                iv.as_deref_mut(),
            );
        }
    } else {
        for i in 0..count {
            if let Some(iv) = iv.as_deref_mut() {
                // C: dst[i] = src[i] ^ iv[i]; tea_crypt_ecb(dst, dst, ..);
                //    memcpy(iv, dst, 8)
                let mut block = [0u8; 8];
                for j in 0..8 {
                    block[j] = src[8 * i + j] ^ iv[j];
                }
                tea_crypt_ecb(ctx, &mut dst[8 * i..], &block, false, None);
                iv[..8].copy_from_slice(&dst[8 * i..8 * i + 8]);
            } else {
                tea_crypt_ecb(ctx, &mut dst[8 * i..], &src[8 * i..], false, None);
            }
        }
    }
}

/// In-place form of [`av_tea_crypt`] (C allows `dst == src`). Each source
/// block is read before its destination block is written, exactly like the
/// C loop, so a snapshot of the input range is processed into `buf`.
pub fn av_tea_crypt_inplace(
    ctx: &AVTEA,
    buf: &mut [u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let n = 8 * count;
    let src = buf[..n].to_vec();
    av_tea_crypt(ctx, &mut buf[..n], &src, count, iv, decrypt);
}
