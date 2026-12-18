//! RKA (RK Audio) decoder - literal port of `libavcodec/rka.c`.
//!
//! RKA is a lossless/near-lossless audio codec: an adaptive binary range
//! coder drives a bank of context models that predict filter coefficients
//! and residual values, which are then fed through a short FIR synthesis
//! filter. 8- and 16-bit output is planar (`u8p` / `s16p`).
//!
//! The C decoder shares a handful of adaptive models and probability arrays
//! between the two channel contexts; that sharing is preserved here (they
//! live on [`RkaDecoder`] and the per-channel [`ChContext`] borrows them
//! explicitly).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_RKA;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::{
    AV_SAMPLE_FMT_S16P, AV_SAMPLE_FMT_U8P, AVBuffer, AVChannelLayout, AVERROR_EOF,
    AVERROR_INVALIDDATA, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `131072 + 2560` history/output samples per channel context.
const BUF_SIZE: usize = 131072 + 2560;
/// Samples kept in front of the decode position for the synthesis filter.
const OFFSET: usize = 2560;

/// `vrq_qfactors[]`.
const VRQ_QFACTORS: [u8; 8] = [3, 3, 2, 2, 1, 1, 1, 1];

/// `av_clip_int16()`.
#[inline]
fn av_clip_int16(a: i32) -> i32 {
    (a << 16) >> 16
}

/// `av_clip_int8()`.
#[inline]
fn av_clip_int8(a: i32) -> i32 {
    ((a.wrapping_add(128)) & !255).wrapping_sub(128)
}

/// `GetByteContext` + range coder state (`ACoder`).
struct ACoder {
    buf: Vec<u8>,
    pos: usize,
    low: u32,
    high: u32,
    value: u32,
}

impl ACoder {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
            low: 0,
            high: 0,
            value: 0,
        }
    }

    fn bytes_left(&self) -> usize {
        self.buf.len() - self.pos
    }

    /// `bytestream2_get_byteu()` - only called when bytes remain.
    fn get_byte(&mut self) -> u8 {
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    /// `bytestream2_get_be32()` (checked): 0 at end of buffer.
    fn get_be32(&mut self) -> u32 {
        if self.bytes_left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_be_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }

    /// `init_acoder()`.
    fn init(&mut self, data: &[u8]) {
        self.buf.clear();
        self.buf.extend_from_slice(data);
        self.pos = 0;
        self.low = 0;
        self.high = 0xffff_ffff;
        self.value = self.get_be32();
    }
}

/// `(uint16_t)-(int16_t)low`: truncate to 16 bits, negate, wrap to u16.
#[inline]
fn neg16(low: u32) -> u32 {
    u32::from((low as u16).wrapping_neg())
}

/// `ac_decode_bool()`.
fn ac_decode_bool(ac: &mut ACoder, freq1: i32, freq2: i32) -> i32 {
    let mut low = ac.low;
    let help = ac.high / (freq2 + freq1) as u32;
    let value = ac.value;
    let add = (freq1 as u32).wrapping_mul(help);
    ac.high = help;

    if value.wrapping_sub(low) >= add {
        low = add.wrapping_add(low);
        ac.low = low;
        let mut high = (freq2 as u32).wrapping_mul(help);
        ac.high = high;
        loop {
            if (low ^ high.wrapping_add(low)) > 0xFF_FFFF {
                if high > 0xFFFF {
                    return 1;
                }
                ac.high = neg16(low);
            }

            if ac.bytes_left() == 0 {
                break;
            }
            ac.value = u32::from(ac.get_byte()) | ac.value.wrapping_shl(8);
            high = ac.high.wrapping_shl(8);
            ac.high = high;
            low = ac.low.wrapping_shl(8);
            ac.low = low;
        }
        return -1;
    }

    let mut add = add;
    ac.high = add;
    loop {
        if (low ^ add.wrapping_add(low)) > 0xFF_FFFF {
            if add > 0xFFFF {
                return 0;
            }
            ac.high = neg16(low);
        }

        if ac.bytes_left() == 0 {
            break;
        }
        ac.value = u32::from(ac.get_byte()) | ac.value.wrapping_shl(8);
        add = ac.high.wrapping_shl(8);
        ac.high = add;
        low = ac.low.wrapping_shl(8);
        ac.low = low;
    }
    -1
}

/// `ac_get_freq()`.
fn ac_get_freq(ac: &mut ACoder, freq: u32, result: &mut i32) -> i32 {
    if freq == 0 {
        return -1;
    }

    let new_high = ac.high / freq;
    ac.high = new_high;

    if new_high == 0 {
        return -1;
    }

    *result = (ac.value.wrapping_sub(ac.low) / new_high) as i32;

    0
}

/// `ac_update()`.
fn ac_update(ac: &mut ACoder, freq: i32, mul: i32) -> i32 {
    let mut low = ac.high.wrapping_mul(freq as u32).wrapping_add(ac.low);
    ac.low = low;
    let mut high = ac.high.wrapping_mul(mul as u32);
    ac.high = high;

    loop {
        if (high.wrapping_add(low) ^ low) > 0xFF_FFFF {
            if high > 0xFFFF {
                return 0;
            }
            ac.high = neg16(low);
        }

        if ac.bytes_left() == 0 {
            break;
        }

        ac.value = ac.value.wrapping_shl(8) | u32::from(ac.get_byte());
        low = ac.low.wrapping_shl(8);
        ac.low = low;
        high = ac.high.wrapping_shl(8);
        ac.high = high;
    }

    -1
}

/// `ac_dec_bit()`.
fn ac_dec_bit(ac: &mut ACoder) -> i32 {
    let mut low = ac.low;
    let mut high = ac.high >> 1;
    ac.high = high;

    if ac.value.wrapping_sub(low) < high {
        loop {
            if (high.wrapping_add(low) ^ low) > 0xFF_FFFF {
                if high > 0xFFFF {
                    return 0;
                }
                ac.high = neg16(low);
            }

            if ac.bytes_left() == 0 {
                break;
            }

            ac.value = ac.value.wrapping_shl(8) | u32::from(ac.get_byte());
            high = ac.high.wrapping_shl(8);
            ac.high = high;
            low = ac.low.wrapping_shl(8);
            ac.low = low;
        }

        return -1;
    }

    low = low.wrapping_add(high);
    ac.low = low;
    loop {
        if (high.wrapping_add(low) ^ low) > 0xFF_FFFF {
            if high > 0xFFFF {
                return 1;
            }
            ac.high = neg16(low);
        }

        if ac.bytes_left() == 0 {
            break;
        }

        ac.value = ac.value.wrapping_shl(8) | u32::from(ac.get_byte());
        high = ac.high.wrapping_shl(8);
        ac.high = high;
        low = ac.low.wrapping_shl(8);
        ac.low = low;
    }

    -1
}

/// `AdaptiveModel`.
#[derive(Clone, Default)]
struct AdaptiveModel {
    last: i32,
    total: i32,
    buf_size: i32,
    sum: i16,
    aprob0: u16,
    aprob1: u16,
    prob: [Vec<u16>; 2],
}

impl AdaptiveModel {
    /// `adaptive_model_init()`.
    fn init(&mut self, buf_size: i32) {
        self.buf_size = buf_size;
        self.sum = 2000;
        self.aprob0 = 0;
        self.aprob1 = 0;
        self.total = 0;

        self.prob[0] = vec![0; (buf_size + 5) as usize];
        self.prob[1] = vec![0; (buf_size + 5) as usize];
    }
}

/// `Model64`.
#[derive(Clone)]
struct Model64 {
    zero: [u32; 2],
    sign: [u32; 2],
    size: u32,
    bits: i32,
    val4: [u16; 65],
    val1: [u16; 65],
}

impl Model64 {
    fn new() -> Self {
        Self {
            zero: [0; 2],
            sign: [0; 2],
            size: 0,
            bits: 0,
            val4: [0; 65],
            val1: [0; 65],
        }
    }
}

/// `FiltCoeffs`.
#[derive(Clone)]
struct FiltCoeffs {
    coeffs: [i32; 257],
    size: u32,
}

impl Default for FiltCoeffs {
    fn default() -> Self {
        Self {
            coeffs: [0; 257],
            size: 0,
        }
    }
}

/// `ChContext` minus the fields shared between channels.
struct ChContext {
    qfactor: i32,
    vrq: i32,
    last_nb_decoded: i32,
    srate_pad: u32,
    pos_idx: u32,

    position: AdaptiveModel,
    fshift: AdaptiveModel,
    nb_segments: AdaptiveModel,
    coeff_bits: [AdaptiveModel; 11],

    mdl64: [[Model64; 11]; 4],

    buf0: Vec<i32>,
    buf1: Vec<i32>,
}

impl ChContext {
    fn new() -> Self {
        Self {
            qfactor: 0,
            vrq: 0,
            last_nb_decoded: 0,
            srate_pad: 0,
            pos_idx: 0,
            position: AdaptiveModel::default(),
            fshift: AdaptiveModel::default(),
            nb_segments: AdaptiveModel::default(),
            coeff_bits: std::array::from_fn(|_| AdaptiveModel::default()),
            mdl64: std::array::from_fn(|_| std::array::from_fn(|_| Model64::new())),
            buf0: vec![0; BUF_SIZE],
            buf1: vec![0; BUF_SIZE],
        }
    }
}

/// `decode_bool()`.
fn decode_bool(
    ac: &mut ACoder,
    bprob0: &mut [u32; 257],
    bprob1: &mut [u32; 257],
    idx: usize,
) -> i32 {
    let x = bprob0[idx];
    if x + bprob1[idx] > 4096 {
        bprob0[idx] = (x >> 1) + 1;
        bprob1[idx] = (bprob1[idx] >> 1) + 1;
    }

    let b = ac_decode_bool(ac, bprob0[idx] as i32, bprob1[idx] as i32);
    if b < 0 {
        return b;
    }

    // bprob[b][idx]++ with b in {0, 1}.
    if b == 0 {
        bprob0[idx] += 1;
    } else {
        bprob1[idx] += 1;
    }

    b
}

/// `amdl_update_prob()`.
fn amdl_update_prob(am: &mut AdaptiveModel, val: i32, diff: i32) {
    am.aprob0 = am.aprob0.wrapping_add(diff as u16);
    if val <= 0 {
        am.prob[0][0] = am.prob[0][0].wrapping_add(diff as u16);
    } else {
        let mut v = val;
        loop {
            am.prob[0][v as usize] = am.prob[0][v as usize].wrapping_add(diff as u16);
            v += v & -v;
            if v >= am.buf_size {
                break;
            }
        }
    }
}

/// `update_ch_subobj()`.
fn update_ch_subobj(am: &mut AdaptiveModel) {
    let mut idx = am.buf_size - 1;

    if idx >= 0 {
        loop {
            let mut prob_idx = i32::from(am.prob[0][idx as usize]);

            let idx2 = idx - 1;
            if idx > 0 {
                let mut idx3 = idx - 1;

                if (idx2 & idx) != idx2 {
                    loop {
                        prob_idx -= i32::from(am.prob[0][idx3 as usize]);
                        idx3 &= idx3 - 1;
                        if (idx2 & idx) == idx3 {
                            break;
                        }
                    }
                }
            }

            let diff = (((prob_idx > 0) as i32) - prob_idx) >> 1;
            amdl_update_prob(am, idx, diff);
            idx -= 1;
            if idx2 < 0 {
                break;
            }
        }
    }

    if am.sum < 8000 {
        am.sum += 200;
    }

    am.aprob1 = (((am.aprob1 as u32) + 1) >> 1) as u16;
}

/// `amdl_decode_int()`.
fn amdl_decode_int(am: &mut AdaptiveModel, ac: &mut ACoder, dst: &mut u32, size: u32) -> i32 {
    let size = size.min((am.buf_size - 1) as u32);

    if i32::from(am.aprob0) >= i32::from(am.sum) {
        update_ch_subobj(am);
    }

    if am.aprob1 != 0
        && (am.total == am.buf_size
            || ac_decode_bool(ac, i32::from(am.aprob0), i32::from(am.aprob1)) == 0)
    {
        if am.total <= 1 {
            (*dst) = am.last as u32;
            amdl_update_prob(am, (*dst) as i32, 1);
            return 0;
        }
        let mut freq;
        if size == (am.buf_size - 1) as u32 {
            freq = u32::from(am.aprob0);
        } else {
            freq = u32::from(am.prob[0][0]);
            let mut j = size as i32;
            while j > 0 {
                freq = freq.wrapping_add(u32::from(am.prob[0][j as usize]));
                j &= j - 1;
            }
        }
        let mut freq_out = 0i32;
        ac_get_freq(ac, freq, &mut freq_out);
        freq = freq_out as u32;
        let mut size2 = am.buf_size >> 1;
        let mut val = u32::from(am.prob[0][0]);
        if freq >= val {
            let mut sum = 0usize;
            let mut j = freq - val;
            while size2 != 0 {
                let v = u32::from(am.prob[0][size2 as usize + sum]);
                if j >= v {
                    sum += size2 as usize;
                    j -= v;
                }
                size2 >>= 1;
            }
            freq -= j;
            val = sum as u32 + 1;
        } else {
            freq = 0;
            val = 0;
        }
        (*dst) = val;
        let mut mul = u32::from(am.prob[0][val as usize]);
        if val > 0 {
            let mut k = val - 1;
            while (val & (val - 1)) != k {
                mul = mul.wrapping_sub(u32::from(am.prob[0][k as usize]));
                k &= k - 1;
            }
        }
        ac_update(ac, freq as i32, mul as i32);
        amdl_update_prob(am, (*dst) as i32, 1);
        return 0;
    }
    am.aprob1 = am.aprob1.wrapping_add(1);
    let mut val = 0i32;
    if size == (am.buf_size - 1) as u32 {
        ac_get_freq(ac, (am.buf_size - am.total) as u32, &mut val);
    } else {
        let mut freq = 1u32;
        (*dst) = 0;
        while (*dst) < size {
            if am.prob[1][(*dst) as usize] == 0 {
                freq += 1;
            }
            (*dst) += 1;
        }
        ac_get_freq(ac, freq, &mut val);
    }
    let mut freq = 0u32;
    (*dst) = 0;
    if val > 0 && am.buf_size > 0 {
        while ((*dst) < size) & ((freq as i32) < val) {
            if am.prob[1][(*dst) as usize] == 0 {
                freq += 1;
            }
            (*dst) += 1;
        }
    }
    if am.prob[1][(*dst) as usize] != 0 {
        loop {
            let v = *dst;
            (*dst) += 1;
            if !(v + 1 < am.buf_size as u32 && am.prob[1][(v + 1) as usize] != 0) {
                break;
            }
        }
    }
    ac_update(ac, freq as i32, 1);
    am.prob[1][(*dst) as usize] = am.prob[1][(*dst) as usize].wrapping_add(1);
    am.total += 1;
    amdl_update_prob(am, (*dst) as i32, 1);
    am.last = (*dst) as i32;

    0
}

/// `mdl64_decode()`.
fn mdl64_decode(ac: &mut ACoder, ctx: &mut Model64, dst: &mut i32) -> i32 {
    let mut val: u32 = 0;
    let mut bits: i32;

    if ctx.zero[0].wrapping_add(ctx.zero[1]) > 4000 {
        ctx.zero[0] = (ctx.zero[0] >> 1) + 1;
        ctx.zero[1] = (ctx.zero[1] >> 1) + 1;
    }
    if ctx.sign[0].wrapping_add(ctx.sign[1]) > 4000 {
        ctx.sign[0] = (ctx.sign[0] >> 1) + 1;
        ctx.sign[1] = (ctx.sign[1] >> 1) + 1;
    }
    let mut sign = ac_decode_bool(ac, ctx.zero[0] as i32, ctx.zero[1] as i32);
    if sign == 0 {
        ctx.zero[0] += 2;
        (*dst) = 0;
        return 0;
    } else if sign < 0 {
        return -1;
    }

    ctx.zero[1] += 2;
    sign = ac_decode_bool(ac, ctx.sign[0] as i32, ctx.sign[1] as i32);
    if sign < 0 {
        return -1;
    }
    ctx.sign[sign as usize] += 1;
    bits = ctx.bits;
    if bits > 0 {
        if bits < 13 {
            let mut v = 0i32;
            ac_get_freq(ac, 1 << bits, &mut v);
            ac_update(ac, v, 1);
            val = v as u32;
        } else {
            let hbits = bits / 2;
            let mut v = 0i32;
            ac_get_freq(ac, 1 << hbits, &mut v);
            ac_update(ac, v, 1);
            val = v as u32;
            ac_get_freq(ac, 1 << (ctx.bits - hbits), &mut bits);
            ac_update(ac, v, 1);
            val = val.wrapping_add((bits as u32) << hbits);
        }
    }
    bits = ctx.size as i32;
    let mut idx: i32 = 0;
    if bits >= 0 {
        loop {
            if ctx.val4[idx as usize].wrapping_add(ctx.val1[idx as usize]) > 2000 {
                ctx.val4[idx as usize] = (ctx.val4[idx as usize] >> 1) + 1;
                ctx.val1[idx as usize] = (ctx.val1[idx as usize] >> 1) + 1;
            }
            let b = ac_decode_bool(
                ac,
                ctx.val4[idx as usize] as i32,
                ctx.val1[idx as usize] as i32,
            );
            if b == 1 {
                ctx.val1[idx as usize] = ctx.val1[idx as usize].wrapping_add(4);
                break;
            } else if b < 0 {
                return -1;
            }
            ctx.val4[idx as usize] = ctx.val4[idx as usize].wrapping_add(4);
            idx += 1;
            if idx > ctx.size as i32 {
                break;
            }
        }
        bits = ctx.size as i32;
        if idx <= bits {
            (*dst) = (val as i32)
                .wrapping_add(1)
                .wrapping_add((idx as u32).wrapping_shl(ctx.bits as u32) as i32);
            if sign != 0 {
                (*dst) = (*dst).wrapping_neg();
            }
            return 0;
        }
    }
    bits += 1;
    while ac_dec_bit(ac) == 0 {
        bits = bits.wrapping_add(64);
    }
    let mut idx_out = 0i32;
    ac_get_freq(ac, 64, &mut idx_out);
    ac_update(ac, idx_out, 1);
    let idx2 = idx_out.wrapping_add(bits);
    (*dst) = (val as i32)
        .wrapping_add(1)
        .wrapping_add((idx2 as u32).wrapping_shl(ctx.bits as u32) as i32);
    if sign != 0 {
        (*dst) = (*dst).wrapping_neg();
    }

    0
}

/// `model64_init()`.
fn model64_init(m: &mut Model64, bits: u32) {
    m.bits = bits as i32;
    m.size = 64;
    m.zero[0] = 1;

    let mut x = (1u32 << (bits >> 1)) + 3;
    x = x.min(20);

    m.zero[1] = x;
    m.sign[0] = 1;
    m.sign[1] = 1;

    for i in 0..65 {
        m.val4[i] = 4;
        m.val1[i] = 1;
    }
}

/// `decode_filt_coeffs()`.
#[allow(clippy::too_many_arguments)]
fn decode_filt_coeffs(
    ac: &mut ACoder,
    bprob0: &mut [u32; 257],
    bprob1: &mut [u32; 257],
    filt_size: &mut AdaptiveModel,
    filt_bits: &mut AdaptiveModel,
    coeff_bits: &mut [AdaptiveModel; 11],
    dst: &mut FiltCoeffs,
) -> i32 {
    let mut val: u32 = 0;
    let mut bits: u32 = 0;
    let mut idx = 0usize;

    if amdl_decode_int(filt_size, ac, &mut dst.size, 256) < 0 {
        return -1;
    }

    if dst.size == 0 {
        return 0;
    }

    if amdl_decode_int(filt_bits, ac, &mut bits, 10) < 0 {
        return -1;
    }

    loop {
        if (idx == 8 || idx == 20) && bits > 0 {
            bits -= 1;
        }

        if bits > 10 {
            return -1;
        }

        if amdl_decode_int(&mut coeff_bits[bits as usize], ac, &mut val, 31) < 0 {
            return -1;
        }

        if val == 31 {
            let mut v = 0i32;
            ac_get_freq(ac, 65536, &mut v);
            ac_update(ac, v, 1);
            val = v as u32;
        }

        if val == 0 {
            dst.coeffs[idx] = 0;
            idx += 1;
        } else {
            let mut freq: u32 = 0;

            if bits > 0 {
                let mut f = 0i32;
                ac_get_freq(ac, 1 << bits, &mut f);
                ac_update(ac, f, 1);
                freq = f as u32;
            }
            dst.coeffs[idx] = freq
                .wrapping_add(1)
                .wrapping_add((val - 1).wrapping_shl(bits)) as i32;
            let sign = decode_bool(ac, bprob0, bprob1, idx);
            if sign < 0 {
                return -1;
            }
            if sign == 1 {
                dst.coeffs[idx] = dst.coeffs[idx].wrapping_neg();
            }
            idx += 1;
        }

        if idx >= dst.size as usize {
            break;
        }
    }

    0
}

/// `decode_filter()`.
#[allow(clippy::too_many_arguments)]
fn decode_filter(
    ac: &mut ACoder,
    bprob0: &mut [u32; 257],
    bprob1: &mut [u32; 257],
    filt_size: &mut AdaptiveModel,
    filt_bits: &mut AdaptiveModel,
    ctx: &mut ChContext,
    bps: i32,
    off0: usize,
    size: u32,
) -> i32 {
    let mut filt = FiltCoeffs::default();
    let mut last_val: i32 = 0;
    let mut idx: u32 = 3;
    let mut bits: u32 = 0;
    let mut m: u32;
    let mut off = off0;

    if ctx.qfactor == 0 {
        if amdl_decode_int(&mut ctx.fshift, ac, &mut bits, 15) < 0 {
            return -1;
        }
        bits &= 31;
    }

    if decode_filt_coeffs(
        ac,
        bprob0,
        bprob1,
        filt_size,
        filt_bits,
        &mut ctx.coeff_bits,
        &mut filt,
    ) < 0
    {
        return -1;
    }

    let split = if size < 512 { size / 2 } else { size >> 4 };

    if size <= 1 {
        return 0;
    }

    let mut x: u32 = 0;
    while x < size {
        if amdl_decode_int(&mut ctx.position, ac, &mut idx, 10) < 0 {
            return -1;
        }

        m = 0;
        idx = (ctx.pos_idx.wrapping_add(idx)) % 11;
        ctx.pos_idx = idx;

        let rsize = split.min(size - x);
        for _ in 0..rsize {
            if off >= ctx.buf0.len() {
                return -1;
            }

            let midx = last_val.wrapping_abs() >> idx;
            let mdl = if midx >= 15 {
                &mut ctx.mdl64[3][idx as usize]
            } else if midx >= 7 {
                &mut ctx.mdl64[2][idx as usize]
            } else if midx >= 4 {
                &mut ctx.mdl64[1][idx as usize]
            } else {
                &mut ctx.mdl64[0][idx as usize]
            };
            let mut val: i32 = 0;
            if mdl64_decode(ac, mdl, &mut val) < 0 {
                return -1;
            }
            last_val = val;

            let mut sum: i32 = 16;
            let src = off - 1;
            for i in 0..(filt.size as usize).min(15) {
                sum = (sum as u32)
                    .wrapping_add((filt.coeffs[i] as u32).wrapping_mul(ctx.buf1[src - i] as u32))
                    as i32;
            }
            sum = (sum as u32).wrapping_mul(2) as i32;
            for i in 15..filt.size as usize {
                sum = (sum as u32)
                    .wrapping_add((filt.coeffs[i] as u32).wrapping_mul(ctx.buf1[src - i] as u32))
                    as i32;
            }
            sum >>= 6;

            if ctx.qfactor == 0 {
                if bits == 0 {
                    ctx.buf1[off] = sum.wrapping_add(val);
                } else {
                    let t = val.wrapping_add(sum >> bits) as u32;
                    ctx.buf1[off] = t
                        .wrapping_mul(1u32 << bits)
                        .wrapping_add(((1u32 << bits) - 1) & (ctx.buf1[off - 1] as u32))
                        as i32;
                }
                ctx.buf0[off] =
                    (ctx.buf1[off] as u32).wrapping_add(ctx.buf0[off - 1] as u32) as i32;
            } else {
                let vv = (val as u32).wrapping_mul(1u32 << ctx.qfactor);
                let mut s2 = (sum as u32)
                    .wrapping_add(ctx.buf0[off - 1] as u32)
                    .wrapping_add(vv) as i32;
                s2 = match bps {
                    16 => av_clip_int16(s2),
                    8 => av_clip_int8(s2),
                    _ => s2,
                };
                ctx.buf1[off] = s2.wrapping_sub(ctx.buf0[off - 1]);
                ctx.buf0[off] = s2;
                m = m.wrapping_add(ctx.buf1[off].wrapping_abs() as u32);
            }

            off += 1;
        }

        if ctx.vrq != 0 {
            let mut sum = 0i32;
            let mut i = m.wrapping_shl(6) / rsize;
            while i > 0 {
                sum += 1;
                i >>= 1;
            }
            sum -= ctx.vrq + 7;
            ctx.qfactor = sum.max(i32::from(VRQ_QFACTORS[(ctx.vrq - 1) as usize]));
        }

        x = x.wrapping_add(split);
    }

    0
}

/// `decode_samples()`.
#[allow(clippy::too_many_arguments)]
fn decode_samples(
    ac: &mut ACoder,
    bprob0: &mut [u32; 257],
    bprob1: &mut [u32; 257],
    filt_size: &mut AdaptiveModel,
    filt_bits: &mut AdaptiveModel,
    ctx: &mut ChContext,
    bps: i32,
    offset: usize,
) -> i32 {
    let mut mode: u32 = 0;

    if amdl_decode_int(&mut ctx.nb_segments, ac, &mut mode, 5) < 0 {
        return -1;
    }

    let segment_size: u32;
    let mut offset2;

    if mode == 5 {
        let mut ss = 0i32;
        if ac_get_freq(ac, ctx.srate_pad >> 2, &mut ss) < 0 {
            return -1;
        }
        ac_update(ac, ss, 1);
        segment_size = (ss as u32).wrapping_mul(4);
        if segment_size > i32::MAX as u32 {
            return -1;
        }
        if decode_filter(
            ac,
            bprob0,
            bprob1,
            filt_size,
            filt_bits,
            ctx,
            bps,
            offset,
            segment_size,
        ) < 0
        {
            return -1;
        }
    } else {
        segment_size = ctx.srate_pad;

        if mode != 0 {
            if mode > 2 {
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset,
                    segment_size / 4,
                ) < 0
                {
                    return -1;
                }
                offset2 = segment_size as usize / 4 + offset;
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset2,
                    segment_size / 4,
                ) < 0
                {
                    return -1;
                }
                offset2 += segment_size as usize / 4;
            } else {
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset,
                    segment_size / 2,
                ) < 0
                {
                    return -1;
                }
                offset2 = segment_size as usize / 2 + offset;
            }
            if mode & 1 != 0 {
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset2,
                    segment_size / 2,
                ) < 0
                {
                    return -1;
                }
            } else {
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset2,
                    segment_size / 4,
                ) < 0
                {
                    return -1;
                }
                if decode_filter(
                    ac,
                    bprob0,
                    bprob1,
                    filt_size,
                    filt_bits,
                    ctx,
                    bps,
                    offset2 + segment_size as usize / 4,
                    segment_size / 4,
                ) < 0
                {
                    return -1;
                }
            }
        } else if decode_filter(
            ac,
            bprob0,
            bprob1,
            filt_size,
            filt_bits,
            ctx,
            bps,
            offset,
            segment_size,
        ) < 0
        {
            return -1;
        }
    }

    segment_size as i32
}

/// `rka_decode_frame()` output sample format.
#[derive(Clone, Copy, PartialEq)]
enum OutFmt {
    S16,
    U8,
}

/// RKA decoder (`ff_rka_decoder`).
pub struct RkaDecoder {
    ac: ACoder,
    ch: [ChContext; 2],
    bprob0: [u32; 257],
    bprob1: [u32; 257],
    filt_size: AdaptiveModel,
    filt_bits: AdaptiveModel,

    bps: i32,
    align: i32,
    channels: i32,
    correlated: i32,
    frame_samples: i32,
    last_nb_samples: i32,
    total_nb_samples: u32,

    sample_rate: i32,
    out_fmt: OutFmt,
    ch_layout: AVChannelLayout,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for RkaDecoder {
    fn default() -> Self {
        Self {
            ac: ACoder::new(),
            ch: [ChContext::new(), ChContext::new()],
            bprob0: [0; 257],
            bprob1: [0; 257],
            filt_size: AdaptiveModel::default(),
            filt_bits: AdaptiveModel::default(),
            bps: 0,
            align: 0,
            channels: 0,
            correlated: 0,
            frame_samples: 0,
            last_nb_samples: 0,
            total_nb_samples: 0,
            sample_rate: 0,
            out_fmt: OutFmt::S16,
            ch_layout: AVChannelLayout::default(),
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl RkaDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `chctx_init()`: reset one channel context and the models it shares
    /// with the other channel.
    fn chctx_init(&mut self, ch: usize) {
        let c = &mut self.ch[ch];
        c.buf0.fill(0);
        c.buf1.fill(0);

        c.srate_pad = (((self.sample_rate as i64) << 13) / 44100 & 0xFFFF_FFFC) as u32;
        c.pos_idx = 1;

        for i in 0..257 {
            self.bprob0[i] = 1;
            self.bprob1[i] = 1;
        }

        for i in 0..11 {
            c.coeff_bits[i].init(32);
            model64_init(&mut c.mdl64[0][i], i as u32);
            model64_init(&mut c.mdl64[1][i], i as u32);
            model64_init(&mut c.mdl64[2][i], i as u32 + 1);
            model64_init(&mut c.mdl64[3][i], i as u32 + 1);
        }

        self.filt_size.init(256);
        self.filt_bits.init(16);
        c.position.init(16);
        c.nb_segments.init(8);
        c.fshift.init(32);
    }

    /// `decode_ch_samples()`.
    fn decode_ch_samples(&mut self, ch: usize) -> i32 {
        if self.ac.bytes_left() == 0 {
            return 0;
        }

        let c = &mut self.ch[ch];
        let last = c.last_nb_decoded as usize;
        if last + OFFSET > BUF_SIZE {
            // Upstream would read out of bounds here; reject instead.
            return -1;
        }
        c.buf0.copy_within(last..last + OFFSET, 0);
        c.buf1.copy_within(last..last + OFFSET, 0);

        let nb_decoded = decode_samples(
            &mut self.ac,
            &mut self.bprob0,
            &mut self.bprob1,
            &mut self.filt_size,
            &mut self.filt_bits,
            &mut self.ch[ch],
            self.bps,
            OFFSET,
        );
        if nb_decoded < 0 {
            return nb_decoded;
        }
        self.ch[ch].last_nb_decoded = nb_decoded;
        nb_decoded
    }

    /// `rka_decode_frame()`.
    fn decode(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        self.ac.init(data);

        for ch in 0..self.channels as usize {
            self.chctx_init(ch);
        }

        let mut nb_samples = self.frame_samples as usize;
        let channels = self.channels as usize;

        let mut out16: Vec<Vec<i16>> = (0..channels)
            .map(|_| Vec::with_capacity(nb_samples))
            .collect();
        let mut out8: Vec<Vec<u8>> = (0..channels)
            .map(|_| Vec::with_capacity(nb_samples))
            .collect();

        let mut n = 0usize;
        if channels == 2 && self.correlated != 0 {
            while n < nb_samples {
                let ret = self.decode_ch_samples(0);
                if ret == 0 {
                    nb_samples = n;
                    break;
                }
                if ret < 0 || n + ret as usize > nb_samples {
                    return Err(AVERROR_INVALIDDATA);
                }

                let ret = self.decode_ch_samples(1);
                if ret == 0 {
                    nb_samples = n;
                    break;
                }
                if ret < 0 || n + ret as usize > nb_samples {
                    return Err(AVERROR_INVALIDDATA);
                }

                let ret = ret as usize;
                match self.out_fmt {
                    OutFmt::S16 => {
                        for i in 0..ret {
                            let l = self.ch[0].buf0[OFFSET + i];
                            let r = self.ch[1].buf0[OFFSET + i];
                            out16[0].push(
                                ((l.wrapping_mul(2).wrapping_add(r).wrapping_add(1)) >> 1) as i16,
                            );
                            out16[1].push(
                                ((l.wrapping_mul(2).wrapping_sub(r).wrapping_add(1)) >> 1) as i16,
                            );
                        }
                    }
                    OutFmt::U8 => {
                        for i in 0..ret {
                            let l = self.ch[0].buf0[OFFSET + i];
                            let r = self.ch[1].buf0[OFFSET + i];
                            out8[0].push(
                                (((l.wrapping_mul(2).wrapping_add(r).wrapping_add(1)) >> 1)
                                    .wrapping_add(0x7f)) as u8,
                            );
                            out8[1].push(
                                (((l.wrapping_mul(2).wrapping_sub(r).wrapping_add(1)) >> 1)
                                    .wrapping_add(0x7f)) as u8,
                            );
                        }
                    }
                }

                n += ret;
            }
        } else {
            while n < nb_samples {
                let mut ret = 0i32;
                for ch in 0..channels {
                    ret = self.decode_ch_samples(ch);
                    if ret == 0 {
                        nb_samples = n;
                        break;
                    }
                    if ret < 0 || n + ret as usize > nb_samples {
                        return Err(AVERROR_INVALIDDATA);
                    }

                    let ret = ret as usize;
                    match self.out_fmt {
                        OutFmt::S16 => {
                            for i in 0..ret {
                                let m = self.ch[ch].buf0[OFFSET + i];
                                out16[ch].push(m as i16);
                            }
                        }
                        OutFmt::U8 => {
                            for i in 0..ret {
                                let m = self.ch[ch].buf0[OFFSET + i];
                                out8[ch].push(m.wrapping_add(0x7f) as u8);
                            }
                        }
                    }
                }
                if ret == 0 {
                    break;
                }
                n += ret as usize;
            }
        }

        if nb_samples < self.frame_samples as usize && nb_samples > self.last_nb_samples as usize {
            nb_samples = self.last_nb_samples as usize;
        }

        let mut frame = AVFrame::new();
        frame.nb_samples = nb_samples as i32;
        frame.sample_rate = self.sample_rate;
        frame.channels = self.channels;
        frame.ch_layout = self.ch_layout.clone();
        match self.out_fmt {
            OutFmt::S16 => {
                frame.format = AV_SAMPLE_FMT_S16P;
                for (i, plane) in out16.iter().enumerate() {
                    let mut bytes = Vec::with_capacity(plane.len() * 2);
                    for v in plane {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
                    frame.data_offset[i] = 0;
                    frame.linesize[i] = (plane.len() * 2) as i32;
                }
            }
            OutFmt::U8 => {
                frame.format = AV_SAMPLE_FMT_U8P;
                for (i, plane) in out8.iter().enumerate() {
                    frame.buf[i] = Some(AVBuffer::from_bytes(plane));
                    frame.data_offset[i] = 0;
                    frame.linesize[i] = plane.len() as i32;
                }
            }
        }

        Ok(Some(frame))
    }
}

impl Decoder for RkaDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ed = &par.extradata;
        self.bps = i32::from(ed[13]);

        self.out_fmt = match self.bps {
            8 => OutFmt::U8,
            16 => OutFmt::S16,
            _ => return Err(AVERROR_INVALIDDATA),
        };

        self.channels = i32::from(ed[12]);
        if !(1..=2).contains(&self.channels) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.sample_rate = par.sample_rate;
        if self.sample_rate <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        self.align = self.channels * (self.bps >> 3);
        let total = u32::from_le_bytes([ed[4], ed[5], ed[6], ed[7]]) / self.align as u32;
        self.total_nb_samples = total;
        self.frame_samples = 131072 / self.align;
        self.last_nb_samples = (total % self.frame_samples as u32) as i32;
        self.correlated = i32::from(ed[15] & 1);

        let mut qfactor = i32::from(ed[14] & 0xf);
        if ed[15] & 4 != 0 {
            qfactor = -qfactor;
        }

        let q = if qfactor < 0 { 2 } else { qfactor };
        let vrq = if qfactor < 0 { -qfactor } else { 0 };
        for c in self.ch.iter_mut() {
            c.qfactor = q;
            c.vrq = vrq;
        }
        if qfactor < 0 {
            for c in self.ch.iter_mut() {
                c.vrq = c.vrq.clamp(1, 8);
            }
        }

        self.ch_layout = AVChannelLayout {
            order: 1,
            nb_channels: self.channels,
            mask: if self.channels == 2 { 0x3 } else { 0x4 },
            map: Vec::new(),
        };

        self.opened = true;
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                if let Some(f) = self.decode(pkt.data())? {
                    self.queue.push_back(f);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed {
                    Err(AVERROR_EOF)
                } else {
                    Err(AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_RKA
    }

    fn name(&self) -> &'static str {
        "rka"
    }
}
