//! `libavutil/aes.c` (release/9.1) port: the AES block cipher.
//!
//! `AVAES` mirrors the C context: 15 round-key blocks, two working-state
//! blocks, the round count and which direction was selected at init. The
//! S-boxes and the four-way multiplication tables are the C runtime
//! initialisers (`aes_init_static`), computed once through a `OnceLock`
//! (the C `AVOnce`). `av_aes_block` is a union in C; [`AesBlock`] keeps the
//! byte array and exposes the `u32`/`u64`/`u8x4` views with native-endian
//! loads and stores, exactly like the union aliases.
//!
//! API mapping vs the C header: `av_aes_alloc()` returns the context by
//! value; [`av_aes_crypt`] keeps the C parameter list and, like C, ignores
//! its `decrypt` argument (the direction is fixed by `av_aes_init`), and
//! [`av_aes_crypt_inplace`] covers the C `dst == src` case.

use std::sync::OnceLock;

use crate::error::averror;

/// `av_aes_block` (aes_internal.h): the 16-byte block union.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AesBlock {
    /// `u8[16]`: the raw bytes.
    pub u8: [u8; 16],
}

impl AesBlock {
    #[inline]
    fn set_u32(&mut self, i: usize, v: u32) {
        self.u8[4 * i..4 * i + 4].copy_from_slice(&v.to_ne_bytes());
    }
    #[inline]
    fn u64(&self, i: usize) -> u64 {
        u64::from_ne_bytes(self.u8[8 * i..8 * i + 8].try_into().unwrap())
    }
    #[inline]
    fn set_u64(&mut self, i: usize, v: u64) {
        self.u8[8 * i..8 * i + 8].copy_from_slice(&v.to_ne_bytes());
    }
    /// `u8x4[a][b]` view.
    #[inline]
    fn u8x4(&self, a: usize, b: usize) -> u8 {
        self.u8[4 * a + b]
    }
}

/// `AVAES` (aes_internal.h): round keys, state and the selected direction.
/// The C `crypt` function pointer is the `decrypt` flag here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVAES {
    /// `round_key[15]`.
    pub round_key: [AesBlock; 15],
    /// `state[2]`.
    pub state: [AesBlock; 2],
    /// `rounds`: 10, 12 or 14.
    pub rounds: i32,
    /// `crypt == aes_decrypt`.
    pub decrypt: bool,
}

impl Default for AVAES {
    fn default() -> Self {
        Self {
            round_key: [AesBlock::default(); 15],
            state: [AesBlock::default(); 2],
            rounds: 0,
            decrypt: false,
        }
    }
}

/// `av_aes_size` (C: `const int av_aes_size = sizeof(AVAES)`).
pub const AV_AES_SIZE: usize = core::mem::size_of::<AVAES>();

/// `av_aes_alloc()`: C returns a zeroed heap context or NULL.
#[must_use]
pub fn av_aes_alloc() -> AVAES {
    AVAES::default()
}

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

struct AesTables {
    sbox: [u8; 256],
    inv_sbox: [u8; 256],
    enc_multbl: [[u32; 256]; 4],
    dec_multbl: [[u32; 256]; 4],
}

static AES_TABLES: OnceLock<AesTables> = OnceLock::new();

fn tables() -> &'static AesTables {
    AES_TABLES.get_or_init(aes_init_static)
}

// ROT(x, s): cast5/aes use left rotate on little-endian, right on big-endian.
#[inline]
fn rot(x: u32, s: u32) -> u32 {
    if cfg!(target_endian = "big") {
        x.rotate_right(s)
    } else {
        x.rotate_left(s)
    }
}

#[inline]
fn mktag(a: u32, b: u32, c: u32, d: u32) -> u32 {
    a | (b << 8) | (c << 16) | (d << 24)
}
#[inline]
fn mkbetag(a: u32, b: u32, c: u32, d: u32) -> u32 {
    d | (c << 8) | (b << 16) | (a << 24)
}

fn init_multbl2(
    tbl: &mut [[u32; 256]; 4],
    c: [i32; 4],
    log8: &[u8; 256],
    alog8: &[u8; 512],
    sbox_arg: &[u8; 256],
) {
    for i in 0..256 {
        let s = sbox_arg[i] as i32;
        if s != 0 {
            let x = log8[s as usize] as i32;
            let k = alog8[(x + log8[c[0] as usize] as i32) as usize] as u32;
            let l = alog8[(x + log8[c[1] as usize] as i32) as usize] as u32;
            let m = alog8[(x + log8[c[2] as usize] as i32) as usize] as u32;
            let n = alog8[(x + log8[c[3] as usize] as i32) as usize] as u32;
            tbl[0][i] = if cfg!(target_endian = "big") {
                mkbetag(k, l, m, n)
            } else {
                mktag(k, l, m, n)
            };
            tbl[1][i] = rot(tbl[0][i], 8);
            tbl[2][i] = rot(tbl[0][i], 16);
            tbl[3][i] = rot(tbl[0][i], 24);
        }
    }
}

fn aes_init_static() -> AesTables {
    let mut log8 = [0u8; 256];
    let mut alog8 = [0u8; 512];
    let mut sbox = [0u8; 256];
    let mut inv_sbox = [0u8; 256];
    let mut j: i32 = 1;

    for i in 0..255 {
        alog8[i] = j as u8;
        alog8[i + 255] = j as u8;
        log8[j as usize] = i as u8;
        j ^= j + j;
        if j > 255 {
            j ^= 0x11B;
        }
    }
    for i in 0..256 {
        j = if i != 0 {
            alog8[(255 - log8[i] as i32) as usize] as i32
        } else {
            0
        };
        j ^= (j << 1) ^ (j << 2) ^ (j << 3) ^ (j << 4);
        j = (j ^ (j >> 8) ^ 99) & 255;
        inv_sbox[j as usize] = i as u8;
        sbox[i] = j as u8;
    }

    let mut enc_multbl = [[0u32; 256]; 4];
    let mut dec_multbl = [[0u32; 256]; 4];
    init_multbl2(
        &mut dec_multbl,
        [0xe, 0x9, 0xd, 0xb],
        &log8,
        &alog8,
        &inv_sbox,
    );
    init_multbl2(
        &mut enc_multbl,
        [0x2, 0x1, 0x1, 0x3],
        &log8,
        &alog8,
        &sbox,
    );
    AesTables {
        sbox,
        inv_sbox,
        enc_multbl,
        dec_multbl,
    }
}

// addkey(): dst = src ^ round_key (128-bit).
#[inline]
fn addkey(dst: &mut AesBlock, src: &AesBlock, round_key: &AesBlock) {
    dst.set_u64(0, src.u64(0) ^ round_key.u64(0));
    dst.set_u64(1, src.u64(1) ^ round_key.u64(1));
}

// addkey_s(): dst = AV_RN64(src) ^ round_key.
#[inline]
fn addkey_s(dst: &mut AesBlock, src: &[u8], round_key: &AesBlock) {
    dst.set_u64(0, u64::from_ne_bytes(src[..8].try_into().unwrap()) ^ round_key.u64(0));
    dst.set_u64(1, u64::from_ne_bytes(src[8..16].try_into().unwrap()) ^ round_key.u64(1));
}

// addkey_d(): AV_WN64(dst) = src ^ round_key.
#[inline]
fn addkey_d(dst: &mut [u8], src: &AesBlock, round_key: &AesBlock) {
    dst[..8].copy_from_slice(&(src.u64(0) ^ round_key.u64(0)).to_ne_bytes());
    dst[8..16].copy_from_slice(&(src.u64(1) ^ round_key.u64(1)).to_ne_bytes());
}

fn subshift(s0: &mut [AesBlock; 2], s: i32, bx: &[u8; 256]) {
    // The C code only reads s0[1] while writing s0[0]; a copy keeps that.
    let src = s0[1];
    let mut d = s0[0];
    let s = s as usize;
    let s1 = 3 - s;
    let s3 = s + 1;

    d.u8[0] = bx[src.u8[0] as usize];
    d.u8[4] = bx[src.u8[4] as usize];
    d.u8[8] = bx[src.u8[8] as usize];
    d.u8[12] = bx[src.u8[12] as usize];
    d.u8[s1] = bx[src.u8[s1 + 4] as usize];
    d.u8[s1 + 4] = bx[src.u8[s1 + 8] as usize];
    d.u8[s1 + 8] = bx[src.u8[s1 + 12] as usize];
    d.u8[s1 + 12] = bx[src.u8[s1] as usize];
    d.u8[2] = bx[src.u8[10] as usize];
    d.u8[10] = bx[src.u8[2] as usize];
    d.u8[6] = bx[src.u8[14] as usize];
    d.u8[14] = bx[src.u8[6] as usize];
    d.u8[s3] = bx[src.u8[s3 + 12] as usize];
    d.u8[s3 + 12] = bx[src.u8[s3 + 8] as usize];
    d.u8[s3 + 8] = bx[src.u8[s3 + 4] as usize];
    d.u8[s3 + 4] = bx[src.u8[s3] as usize];

    s0[0] = d;
}

#[inline]
fn mix_core(multbl: &[[u32; 256]; 4], a: u8, b: u8, c: u8, d: u8) -> u32 {
    multbl[0][a as usize] ^ multbl[1][b as usize] ^ multbl[2][c as usize] ^ multbl[3][d as usize]
}

fn mix(state: &mut [AesBlock; 2], multbl: &[[u32; 256]; 4], s1: i32, s3: i32) {
    let src = state[1];
    let s1 = s1 as usize;
    let s3 = s3 as usize;
    state[0].set_u32(
        0,
        mix_core(multbl, src.u8x4(0, 0), src.u8x4(s1, 1), src.u8x4(2, 2), src.u8x4(s3, 3)),
    );
    state[0].set_u32(
        1,
        mix_core(
            multbl,
            src.u8x4(1, 0),
            src.u8x4(s3 - 1, 1),
            src.u8x4(3, 2),
            src.u8x4(s1 - 1, 3),
        ),
    );
    state[0].set_u32(
        2,
        mix_core(multbl, src.u8x4(2, 0), src.u8x4(s3, 1), src.u8x4(0, 2), src.u8x4(s1, 3)),
    );
    state[0].set_u32(
        3,
        mix_core(
            multbl,
            src.u8x4(3, 0),
            src.u8x4(s1 - 1, 1),
            src.u8x4(1, 2),
            src.u8x4(s3 - 1, 3),
        ),
    );
}

fn aes_crypt(a: &mut AVAES, s: i32, bx: &[u8; 256], multbl: &[[u32; 256]; 4]) {
    for r in (1..a.rounds).rev() {
        mix(&mut a.state, multbl, 3 - s, 1 + s);
        let src = a.state[0];
        addkey(&mut a.state[1], &src, &a.round_key[r as usize]);
    }
    subshift(&mut a.state, s, bx);
}

#[allow(clippy::too_many_arguments)]
fn aes_encrypt(
    a: &mut AVAES,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    mut iv: Option<&mut [u8]>,
    rounds: i32,
    t: &AesTables,
) {
    for i in 0..count {
        let o = 16 * i;
        addkey_s(&mut a.state[1], &src[o..], &a.round_key[rounds as usize]);
        if let Some(iv) = iv.as_deref_mut() {
            let st = a.state[1];
            addkey_s(&mut a.state[1], iv, &st);
        }
        aes_crypt(a, 2, &t.sbox, &t.enc_multbl);
        addkey_d(&mut dst[o..], &a.state[0], &a.round_key[0]);
        if let Some(iv) = iv.as_deref_mut() {
            iv[..16].copy_from_slice(&dst[o..o + 16]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn aes_decrypt(
    a: &mut AVAES,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    mut iv: Option<&mut [u8]>,
    rounds: i32,
    t: &AesTables,
) {
    for i in 0..count {
        let o = 16 * i;
        addkey_s(&mut a.state[1], &src[o..], &a.round_key[rounds as usize]);
        aes_crypt(a, 0, &t.inv_sbox, &t.dec_multbl);
        if let Some(iv) = iv.as_deref_mut() {
            let st = a.state[0];
            addkey_s(&mut a.state[0], iv, &st);
            iv[..16].copy_from_slice(&src[o..o + 16]);
        }
        addkey_d(&mut dst[o..], &a.state[0], &a.round_key[0]);
    }
}

/// `av_aes_crypt()`: process `count` 16-byte blocks; `iv` selects CBC and
/// is updated in place. Like C, `decrypt` is ignored: the direction is the
/// one passed to [`av_aes_init`].
pub fn av_aes_crypt(
    a: &mut AVAES,
    dst: &mut [u8],
    src: &[u8],
    count: usize,
    iv: Option<&mut [u8]>,
    _decrypt: bool,
) {
    let t = tables();
    let rounds = a.rounds;
    if a.decrypt {
        aes_decrypt(a, dst, src, count, iv, rounds, t);
    } else {
        aes_encrypt(a, dst, src, count, iv, rounds, t);
    }
}

/// In-place form of [`av_aes_crypt`] (C allows `dst == src`).
pub fn av_aes_crypt_inplace(
    a: &mut AVAES,
    buf: &mut [u8],
    count: usize,
    iv: Option<&mut [u8]>,
    decrypt: bool,
) {
    let n = 16 * count;
    let src = buf[..n].to_vec();
    av_aes_crypt(a, &mut buf[..n], &src, count, iv, decrypt);
}

/// Write `bytes` into the 15-block round-key array starting at byte `pos`.
/// Bytes past the 240-byte array land in `state[0]` in C; they are dead, so
/// they are dropped here.
fn store_round_key(a: &mut AVAES, pos: usize, bytes: &[u8]) {
    let n = bytes.len().min(240 - pos);
    for i in 0..n {
        a.round_key[(pos + i) / 16].u8[(pos + i) % 16] = bytes[i];
    }
}

/// `av_aes_init()`: expand a 128/192/256-bit key and prepare the round keys
/// for encryption or decryption. `key` must hold at least `key_bits / 8`
/// bytes for a valid `key_bits`.
pub fn av_aes_init(a: &mut AVAES, key: &[u8], key_bits: i32, decrypt: i32) -> i32 {
    let kc_i = key_bits >> 5;
    let rounds = kc_i + 6;

    a.rounds = rounds;
    a.decrypt = decrypt != 0;

    let t = tables();

    if key_bits != 128 && key_bits != 192 && key_bits != 256 {
        return averror(22);
    }
    let kc = kc_i as usize;

    let mut tk = [[0u8; 4]; 8];
    for i in 0..kc * 4 {
        tk[i / 4][i % 4] = key[i];
    }
    // C: memcpy(a->round_key[0].u8, key, KC*4) - for AES-256 this spills
    // into round_key[1] (which holds the second key half, as required).
    store_round_key(a, 0, &key[..kc * 4]);

    let mut rconpointer = 0usize;
    let mut pos = kc * 4;
    while pos < (rounds as usize + 1) * 16 {
        for i in 0..4 {
            tk[0][i] ^= t.sbox[tk[kc - 1][(i + 1) & 3] as usize];
        }
        tk[0][0] ^= RCON[rconpointer];
        rconpointer += 1;

        for j in 1..kc {
            if kc != 8 || j != kc >> 1 {
                for i in 0..4 {
                    tk[j][i] ^= tk[j - 1][i];
                }
            } else {
                for i in 0..4 {
                    tk[j][i] ^= t.sbox[tk[j - 1][i] as usize];
                }
            }
        }

        // C memcpy()s KC*4 bytes at round_key + pos. For AES-256 the last
        // iteration writes 16 bytes past round_key[14] into state[0]; that
        // scratch is dead (state is fully overwritten before any read), so
        // the tail is dropped here.
        let mut flat = [0u8; 32];
        for j in 0..kc {
            flat[4 * j..4 * j + 4].copy_from_slice(&tk[j]);
        }
        store_round_key(a, pos, &flat[..kc * 4]);
        pos += kc * 4;
    }

    if decrypt != 0 {
        for i in 1..rounds as usize {
            let mut tmp = [AesBlock::default(); 3];
            tmp[2] = a.round_key[i];
            let mut pair = [tmp[1], tmp[2]];
            subshift(&mut pair, 0, &t.sbox);
            tmp[1] = pair[0];
            let mut st = [tmp[0], tmp[1]];
            mix(&mut st, &t.dec_multbl, 1, 3);
            a.round_key[i] = st[0];
        }
    } else {
        for i in 0..((rounds + 1) >> 1) as usize {
            a.round_key.swap(i, rounds as usize - i);
        }
    }

    0
}
