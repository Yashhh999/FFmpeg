//! `libavutil/lfg.c` (release/9.1) port: the MD5-seeded lagged Fibonacci
//! PRNG used across FFmpeg.
//!
//! `AVLFG` is the C context (`state[64]` plus the signed `index`). The
//! `static inline` generators of `lfg.h` ([`av_lfg_get`], [`av_mlfg_get`])
//! use C unsigned wrap-around, kept explicit with `wrapping_*` here.
//! `av_lfg_init()` seeds the state with 14 rounds of MD5 over a 16-byte
//! buffer (seed written little-endian at offset 0, round counter at byte 4),
//! exactly like upstream.
//!
//! API mapping vs the C header: `av_lfg_init_from_data()` takes the data
//! slice (the C `length` is `data.len()`) and returns the C `int`: 0 or
//! `AVERROR(EINVAL)` when `length > UINT_MAX / 128`.

use crate::crc::{av_crc, av_crc_get_table, AvCrcId};
use crate::error::averror;
use crate::hashes::av_md5_sum;
use crate::intreadwrite::{av_rl32, av_wl32};

const EINVAL: i32 = 22;

/// `AVLFG` (libavutil/lfg.h): the 64-word state and the current index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AVLFG {
    pub state: [u32; 64],
    pub index: i32,
}

impl Default for AVLFG {
    fn default() -> Self {
        Self {
            state: [0; 64],
            index: 0,
        }
    }
}

/// `av_lfg_init()`: MD5-seed all 64 state words and reset the index.
pub fn av_lfg_init(c: &mut AVLFG, seed: u32) {
    let mut tmp = [0u8; 16];

    let mut i = 8;
    while i < 64 {
        av_wl32(&mut tmp, seed);
        tmp[4] = i as u8;
        // C: av_md5_sum(tmp, tmp, 16) — in place.
        let input = tmp;
        av_md5_sum(&mut tmp, &input);
        c.state[i] = av_rl32(&tmp);
        c.state[i + 1] = av_rl32(&tmp[4..]);
        c.state[i + 2] = av_rl32(&tmp[8..]);
        c.state[i + 3] = av_rl32(&tmp[12..]);
        i += 4;
    }
    c.index = 0;
}

/// `av_lfg_get()` (static inline in lfg.h): next 32-bit value of the ALFG.
#[inline]
pub fn av_lfg_get(c: &mut AVLFG) -> u32 {
    let a = c.state[(c.index.wrapping_sub(24) & 63) as usize]
        .wrapping_add(c.state[(c.index.wrapping_sub(55) & 63) as usize]);
    c.state[(c.index & 63) as usize] = a;
    c.index = c.index.wrapping_add(1);
    a
}

/// `av_mlfg_get()` (static inline in lfg.h): next 32-bit value of the MLFG.
#[inline]
pub fn av_mlfg_get(c: &mut AVLFG) -> u32 {
    let a = c.state[(c.index.wrapping_sub(55) & 63) as usize];
    let b = c.state[(c.index.wrapping_sub(24) & 63) as usize];
    let a = 2u32
        .wrapping_mul(a)
        .wrapping_mul(b)
        .wrapping_add(a)
        .wrapping_add(b);
    c.state[(c.index & 63) as usize] = a;
    c.index = c.index.wrapping_add(1);
    a
}

/// `av_bmg_get()`: two Gaussian samples via Box-Muller using the LFG.
pub fn av_bmg_get(lfg: &mut AVLFG, out: &mut [f64; 2]) {
    let (mut x1, mut x2, mut w);
    loop {
        x1 = 2.0 / (u32::MAX as f64) * (av_lfg_get(lfg) as f64) - 1.0;
        x2 = 2.0 / (u32::MAX as f64) * (av_lfg_get(lfg) as f64) - 1.0;
        w = x1 * x1 + x2 * x2;
        // C: do { ... } while (w >= 1.0) — negation keeps NaN behavior.
        if !(w >= 1.0) {
            break;
        }
    }

    w = ((-2.0 * w.ln()) / w).sqrt();
    out[0] = x1 * w;
    out[1] = x2 * w;
}

/// `av_lfg_init_from_data()`: seed the state from 64 CRC-32 segments of
/// `data`. Returns the C `int`: 0 on success, `AVERROR(EINVAL)` when
/// `data.len() > UINT_MAX / 128` (avoids the C integer overflow).
pub fn av_lfg_init_from_data(c: &mut AVLFG, data: &[u8]) -> i32 {
    // C: if (length > (UINT_MAX / 128U)) return AVERROR(EINVAL);
    if data.len() > (u32::MAX / 128) as usize {
        return averror(EINVAL);
    }

    c.index = 0;
    // av_crc_get_table(AV_CRC_32_IEEE) can't fail: the table is built in.
    let avcrc = av_crc_get_table(AvCrcId::Crc32Ieee).expect("AV_CRC_32_IEEE table exists");
    let mut crc = 1u32;
    let mut beg = 0usize;
    for segm in 0..64usize {
        let end = ((segm + 1) * data.len()) / 64;
        crc = av_crc(avcrc, crc, &data[beg..end]);
        c.state[segm] = crc;
        beg = end;
    }
    0
}
