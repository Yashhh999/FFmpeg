//! `libavutil/xtea.c` (release/9.1) port: the 32-bit XTEA block cipher in
//! both big-endian and little-endian key/data conventions.
//!
//! The default (non `CONFIG_SMALL`) build is ported literally: the 32
//! unrolled `DSTEP`/`ESTEP` rounds with their exact folding constants.
//! `AVXTEA` is the C header struct (`key[16]`, of which four words are
//! used). `AV_RB32`/`AV_WB32`/`AV_RL32`/`AV_WL32` map to
//! [`crate::intreadwrite`].
//!
//! API mapping vs the C header: `av_xtea_alloc()` returns the context by
//! value; the crypt functions take slices, and [`av_xtea_crypt_inplace`] /
//! [`av_xtea_le_crypt_inplace`] cover the C `dst == src` case.

use crate::intreadwrite::{av_rb32, av_rl32, av_wb32, av_wl32};

/// XTEA round delta (`0x9E3779B9`).
pub const XTEA_DELTA: u32 = 0x9E37_79B9;

/// `AVXTEA` (libavutil/xtea.h).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AVXTEA {
    pub key: [u32; 16],
}

/// `av_xtea_alloc()`: C returns a zeroed heap context or NULL.
#[must_use]
pub fn av_xtea_alloc() -> AVXTEA {
    AVXTEA::default()
}

/// `av_xtea_init()`: key words are read big-endian.
pub fn av_xtea_init(ctx: &mut AVXTEA, key: &[u8]) {
    for i in 0..4 {
        ctx.key[i] = av_rb32(&key[i << 2..]);
    }
}

/// `av_xtea_le_init()`: key words are read little-endian.
pub fn av_xtea_le_init(ctx: &mut AVXTEA, key: &[u8]) {
    for i in 0..4 {
        ctx.key[i] = av_rl32(&key[i << 2..]);
    }
}

/// `xtea_crypt_ecb()`: one 8-byte big-endian block.
fn xtea_crypt_ecb(ctx: &AVXTEA, dst: &mut [u8], src: &[u8], decrypt: bool, iv: Option<&mut [u8]>) {
    let k0 = ctx.key[0];
    let k1 = ctx.key[1];
    let k2 = ctx.key[2];
    let k3 = ctx.key[3];

    let mut v0 = av_rb32(src);
    let mut v1 = av_rb32(&src[4..]);

    if decrypt {
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xC6EF3720u32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xC6EF3720u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x28B7BD67u32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x28B7BD67u32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x8A8043AEu32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x8A8043AEu32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xEC48C9F5u32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xEC48C9F5u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x4E11503Cu32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x4E11503Cu32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xAFD9D683u32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xAFD9D683u32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x11A25CCAu32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x11A25CCAu32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x736AE311u32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x736AE311u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xD5336958u32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xD5336958u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x36FBEF9Fu32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x36FBEF9Fu32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x98C475E6u32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x98C475E6u32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xFA8CFC2Du32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xFA8CFC2Du32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x5C558274u32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x5C558274u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xBE1E08BBu32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xBE1E08BBu32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x1FE68F02u32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x1FE68F02u32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x81AF1549u32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x81AF1549u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xE3779B90u32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xE3779B90u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x454021D7u32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x454021D7u32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xA708A81Eu32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xA708A81Eu32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x08D12E65u32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x08D12E65u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x6A99B4ACu32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x6A99B4ACu32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xCC623AF3u32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xCC623AF3u32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x2E2AC13Au32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x2E2AC13Au32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x8FF34781u32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x8FF34781u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xF1BBCDC8u32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xF1BBCDC8u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x5384540Fu32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x5384540Fu32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xB54CDA56u32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xB54CDA56u32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x1715609Du32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x1715609Du32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x78DDE6E4u32.wrapping_add(k0)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x78DDE6E4u32.wrapping_sub(0x9E3779B9).wrapping_add(k3)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xDAA66D2Bu32.wrapping_add(k1)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xDAA66D2Bu32.wrapping_sub(0x9E3779B9).wrapping_add(k2)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x3C6EF372u32.wrapping_add(k2)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x3C6EF372u32.wrapping_sub(0x9E3779B9).wrapping_add(k1)));
        v1 = v1.wrapping_sub((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x9E3779B9u32.wrapping_add(k3)));
        v0 = v0.wrapping_sub((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x9E3779B9u32.wrapping_sub(0x9E3779B9).wrapping_add(k0)));
        if let Some(iv) = iv {
            v0 ^= av_rb32(iv);
            v1 ^= av_rb32(&iv[4..]);
            iv[..8].copy_from_slice(&src[..8]);
        }
    } else {
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x00000000u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x00000000u32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x9E3779B9u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x9E3779B9u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x3C6EF372u32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x3C6EF372u32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xDAA66D2Bu32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xDAA66D2Bu32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x78DDE6E4u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x78DDE6E4u32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x1715609Du32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x1715609Du32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xB54CDA56u32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xB54CDA56u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x5384540Fu32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x5384540Fu32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xF1BBCDC8u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xF1BBCDC8u32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x8FF34781u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x8FF34781u32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x2E2AC13Au32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x2E2AC13Au32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xCC623AF3u32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xCC623AF3u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x6A99B4ACu32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x6A99B4ACu32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x08D12E65u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x08D12E65u32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xA708A81Eu32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xA708A81Eu32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x454021D7u32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x454021D7u32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xE3779B90u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xE3779B90u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x81AF1549u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x81AF1549u32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x1FE68F02u32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x1FE68F02u32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xBE1E08BBu32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xBE1E08BBu32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x5C558274u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x5C558274u32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xFA8CFC2Du32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xFA8CFC2Du32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x98C475E6u32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x98C475E6u32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x36FBEF9Fu32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x36FBEF9Fu32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xD5336958u32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xD5336958u32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x736AE311u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x736AE311u32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x11A25CCAu32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x11A25CCAu32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xAFD9D683u32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xAFD9D683u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x4E11503Cu32.wrapping_add(k0)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x4E11503Cu32.wrapping_add(0x9E3779B9).wrapping_add(k1)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0xEC48C9F5u32.wrapping_add(k1)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0xEC48C9F5u32.wrapping_add(0x9E3779B9).wrapping_add(k0)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x8A8043AEu32.wrapping_add(k2)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x8A8043AEu32.wrapping_add(0x9E3779B9).wrapping_add(k3)));
        v0 = v0.wrapping_add((((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1)) ^ (0x28B7BD67u32.wrapping_add(k3)));
        v1 = v1.wrapping_add((((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0)) ^ (0x28B7BD67u32.wrapping_add(0x9E3779B9).wrapping_add(k2)));
    }

    av_wb32(dst, v0);
    av_wb32(&mut dst[4..], v1);
}

/// `xtea_le_crypt_ecb()`: one 8-byte little-endian block (always the
/// compact loop upstream, also for `CONFIG_SMALL`).
fn xtea_le_crypt_ecb(
    ctx: &AVXTEA,
    dst: &mut [u8],
    src: &[u8],
    decrypt: bool,
    iv: Option<&mut [u8]>,
) {
    let mut v0 = av_rl32(src);
    let mut v1 = av_rl32(&src[4..]);

    if decrypt {
        let delta = XTEA_DELTA;
        let mut sum = delta.wrapping_mul(32);
        for _ in 0..32 {
            v1 = v1.wrapping_sub(
                (((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0))
                    ^ sum.wrapping_add(ctx.key[(sum >> 11) as usize & 3]),
            );
            sum = sum.wrapping_sub(delta);
            v0 = v0.wrapping_sub(
                (((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1))
                    ^ sum.wrapping_add(ctx.key[sum as usize & 3]),
            );
        }
        if let Some(iv) = iv {
            v0 ^= av_rl32(iv);
            v1 ^= av_rl32(&iv[4..]);
            iv[..8].copy_from_slice(&src[..8]);
        }
    } else {
        let mut sum = 0u32;
        let delta = XTEA_DELTA;
        for _ in 0..32 {
            v0 = v0.wrapping_add(
                (((v1 << 4) ^ (v1 >> 5)).wrapping_add(v1))
                    ^ sum.wrapping_add(ctx.key[sum as usize & 3]),
            );
            sum = sum.wrapping_add(delta);
            v1 = v1.wrapping_add(
                (((v0 << 4) ^ (v0 >> 5)).wrapping_add(v0))
                    ^ sum.wrapping_add(ctx.key[(sum >> 11) as usize & 3]),
            );
        }
    }

    av_wl32(dst, v0);
    av_wl32(&mut dst[4..], v1);
}

fn xtea_crypt_count(
    ctx: &AVXTEA,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    mut iv: Option<&mut [u8]>,
    decrypt: bool,
    crypt: fn(&AVXTEA, &mut [u8], &[u8], bool, Option<&mut [u8]>),
) {
    if decrypt {
        for i in 0..count {
            crypt(ctx, &mut dst[8 * i..], &src[8 * i..], true, iv.as_deref_mut());
        }
    } else {
        for i in 0..count {
            if let Some(iv) = iv.as_deref_mut() {
                let mut block = [0u8; 8];
                for j in 0..8 {
                    block[j] = src[8 * i + j] ^ iv[j];
                }
                crypt(ctx, &mut dst[8 * i..], &block, false, None);
                iv[..8].copy_from_slice(&dst[8 * i..8 * i + 8]);
            } else {
                crypt(ctx, &mut dst[8 * i..], &src[8 * i..], false, None);
            }
        }
    }
}

/// `av_xtea_crypt()`: big-endian, `count` 8-byte blocks, CBC when `iv` is
/// present (updated in place) else ECB.
pub fn av_xtea_crypt(
    ctx: &AVXTEA,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    xtea_crypt_count(ctx, dst, src, count, iv, decrypt, xtea_crypt_ecb);
}

/// `av_xtea_le_crypt()`: little-endian variant of [`av_xtea_crypt`].
pub fn av_xtea_le_crypt(
    ctx: &AVXTEA,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    xtea_crypt_count(ctx, dst, src, count, iv, decrypt, xtea_le_crypt_ecb);
}

/// In-place form of [`av_xtea_crypt`] (C allows `dst == src`).
pub fn av_xtea_crypt_inplace(
    ctx: &AVXTEA,
    buf: &mut [u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let n = 8 * count;
    let src = buf[..n].to_vec();
    av_xtea_crypt(ctx, &mut buf[..n], &src, count, iv, decrypt);
}

/// In-place form of [`av_xtea_le_crypt`] (C allows `dst == src`).
pub fn av_xtea_le_crypt_inplace(
    ctx: &AVXTEA,
    buf: &mut [u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let n = 8 * count;
    let src = buf[..n].to_vec();
    av_xtea_le_crypt(ctx, &mut buf[..n], &src, count, iv, decrypt);
}
