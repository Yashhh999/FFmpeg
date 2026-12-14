//! WavPack decoder — port of `libavcodec/wavpack.c` PCM/float paths
//! (lossless + lossy hybrid, mono/stereo/false-stereo/multichannel
//! blocks). DSD blocks are rejected (documented deviation: upstream
//! decodes them via swresample DSD->PCM or raw DSD output, neither of
//! which this CLI supports).

use crate::wavpack_tables::{EXP2_TABLE, LOG2_TABLE};
use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVRational, AVERROR_EOF, AVERROR_INVALIDDATA};

const MAX_TERMS: usize = 16;
const MAX_TERM: usize = 8;

const WV_MONO: u32 = 0x0000_0004;
const WV_JOINT_STEREO: u32 = 0x0000_0010;
const WV_FLOAT_DATA: u32 = 0x0000_0080;
const WV_FALSE_STEREO: u32 = 0x4000_0000;
const WV_DSD_DATA: u32 = 0x8000_0000;
const WV_HYBRID_MODE: u32 = 0x0000_0008;
const WV_HYBRID_BITRATE: u32 = 0x0000_0200;
const WV_INITIAL_BLOCK: u32 = 0x0000_0800;
const WV_FINAL_BLOCK: u32 = 0x0000_1000;
const WV_SINGLE_BLOCK: u32 = WV_INITIAL_BLOCK | WV_FINAL_BLOCK;

const WV_RATES: [i32; 16] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000, 0,
];

fn wp_exp2(val_in: i32) -> i32 {
    let mut val = val_in as i16;
    let neg = if val < 0 {
        val = val.wrapping_neg();
        true
    } else {
        false
    };
    let mut res = EXP2_TABLE[(val as u16 & 0xFF) as usize] as i32 | 0x100;
    val >>= 8;
    if (val as u32) > 31 {
        return i32::MIN;
    }
    res = if val > 9 { res << (val - 9) } else { res >> (9 - val) };
    if neg { -res } else { res }
}

fn wp_log2(mut val: u32) -> i32 {
    if val == 0 {
        return 0;
    }
    if val == 1 {
        return 256;
    }
    val = val.wrapping_add(val >> 9);
    let bits = (31 - val.leading_zeros()) as i32 + 1;
    if bits < 9 {
        (bits << 8) + LOG2_TABLE[((val << (9 - bits)) & 0xFF) as usize] as i32
    } else {
        (bits << 8) + LOG2_TABLE[((val >> (bits - 9)) & 0xFF) as usize] as i32
    }
}

fn av_log2(v: u32) -> i32 {
    if v == 0 { 0 } else { (31 - v.leading_zeros()) as i32 }
}

#[derive(Debug, Clone, Copy, Default)]
struct Decorr {
    value: i32,
    delta: i32,
    weight_a: i32,
    weight_b: i32,
    samples_a: [i32; MAX_TERM],
    samples_b: [i32; MAX_TERM],
    sum_a: i32,
    sum_b: i32,
}

#[derive(Debug, Clone, Copy, Default)]
struct WvChannel {
    median: [i32; 3],
    slow_level: i32,
    error_limit: i32,
    bitrate_acc: u32,
    bitrate_delta: u32,
}

impl WvChannel {
    fn get_med(&self, n: usize) -> i32 {
        (self.median[n] >> 4) + 1
    }
    fn dec_med(&mut self, n: usize) {
        // DEC_MED(n): median -= ((int)(median + (128U>>n) - 2) / (128>>n)) * 2U
        let shift = 128u32 >> n;
        let v = (self.median[n] as u32).wrapping_add(shift).wrapping_sub(2) as i32;
        let sub = v / shift as i32;
        self.median[n] = self.median[n].wrapping_sub(sub.wrapping_mul(2));
    }
    fn inc_med(&mut self, n: usize) {
        let shift = 128u32 >> n;
        let v = (self.median[n] as u32).wrapping_add(shift) as i32;
        let add = v / shift as i32;
        self.median[n] = self.median[n].wrapping_add(add.wrapping_mul(5));
    }
}

fn level_decay(a: i32) -> i32 {
    a.wrapping_add(0x80) >> 8
}

#[derive(Debug, Default)]
struct FrameCtx {
    frame_flags: u32,
    stereo: bool,
    stereo_in: bool,
    joint: bool,
    crc_expected: u32,
    got_extra_bits: bool,
    crc_extra_expected: u32,
    samples: i32,
    terms: usize,
    decorr: [Decorr; MAX_TERMS],
    zero: bool,
    one: bool,
    zeroes: i32,
    extra_bits: i32,
    and_mask: i32,
    or_mask: i32,
    shift: i32,
    post_shift: i32,
    hybrid: bool,
    hybrid_bitrate: bool,
    hybrid_maxclip: i32,
    hybrid_minclip: i32,
    float_flag: i32,
    float_shift: i32,
    float_max_exp: i32,
    ch: [WvChannel; 2],
}

struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn left(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn get_u8(&mut self) -> u8 {
        let v = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        v
    }
    fn get_le16(&mut self) -> u16 {
        let lo = self.get_u8() as u16;
        let hi = self.get_u8() as u16;
        lo | (hi << 8)
    }
    fn get_le24(&mut self) -> u32 {
        let a = self.get_u8() as u32;
        let b = self.get_u8() as u32;
        let c = self.get_u8() as u32;
        a | (b << 8) | (c << 16)
    }
    fn get_le32(&mut self) -> u32 {
        let a = self.get_le16() as u32;
        let b = self.get_le16() as u32;
        a | (b << 16)
    }
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.data.len());
    }
}

fn get_unary_0_33(gb: &mut GetBitContext) -> i32 {
    // get_unary(gb, 0, 33): count one-bits until first zero (LE reader)
    let mut i = 0i32;
    while i < 33 && gb.get_bits_le(1) != 0 {
        i += 1;
    }
    i
}

fn get_tail(gb: &mut GetBitContext, k: u32) -> u32 {
    if k < 1 {
        return 0;
    }
    let p = av_log2(k);
    let e = ((1i64 << (p + 1)) - k as i64 - 1) as u32;
    let mut res = gb.get_bits_le(p);
    if res >= e {
        res = res * 2 - e + gb.get_bits_le(1);
    }
    res
}

impl FrameCtx {
    fn update_error_limit(&mut self) -> Result<(), i32> {
        let n = if self.stereo_in { 2 } else { 1 };
        let mut br = [0i32; 2];
        let mut sl = [0i32; 2];
        for i in 0..n {
            if self.ch[i].bitrate_acc > u32::MAX - self.ch[i].bitrate_delta {
                return Err(AVERROR_INVALIDDATA);
            }
            self.ch[i].bitrate_acc += self.ch[i].bitrate_delta;
            br[i] = (self.ch[i].bitrate_acc >> 16) as i32;
            sl[i] = level_decay(self.ch[i].slow_level);
        }
        if self.stereo_in && self.hybrid_bitrate {
            let balance = (sl[1] - sl[0] + br[1] + 1) >> 1;
            if balance > br[0] {
                br[1] = br[0] * 2;
                br[0] = 0;
            } else if -balance > br[0] {
                br[0] *= 2;
                br[1] = 0;
            } else {
                br[1] = br[0] + balance;
                br[0] = br[0] - balance;
            }
        }
        for i in 0..n {
            if self.hybrid_bitrate {
                if sl[i] - br[i] > -0x100 {
                    self.ch[i].error_limit = wp_exp2(sl[i] - br[i] + 0x100);
                } else {
                    self.ch[i].error_limit = 0;
                }
            } else {
                self.ch[i].error_limit = wp_exp2(br[i]);
            }
        }
        Ok(())
    }

    /// Returns (value, last). On error-path returns (0, true) like upstream.
    fn get_value(&mut self, gb: &mut GetBitContext, channel: usize) -> (i32, bool) {
        let mut last = false;
        if (self.ch[0].median[0] as u32) < 2
            && (self.ch[1].median[0] as u32) < 2
            && !self.zero
            && !self.one
        {
            if self.zeroes != 0 {
                self.zeroes -= 1;
                if self.zeroes != 0 {
                    let c = &mut self.ch[channel];
                    c.slow_level -= level_decay(c.slow_level);
                    return (0, false);
                }
            } else {
                let mut t = get_unary_0_33(gb);
                if t >= 2 {
                    if t >= 32 || gb.bits_left() < t - 1 {
                        last = true;
                        t = 0;
                    } else {
                        t = gb.get_bits_le(t - 1) as i32 | (1 << (t - 1));
                    }
                } else if gb.bits_left() < 0 {
                    last = true;
                }
                if last {
                    return (0, true);
                }
                self.zeroes = t;
                if self.zeroes != 0 {
                    self.ch[0].median = [0; 3];
                    self.ch[1].median = [0; 3];
                    let c = &mut self.ch[channel];
                    c.slow_level -= level_decay(c.slow_level);
                    return (0, false);
                }
            }
        }

        let t: i32;
        if self.zero {
            t = 0;
            self.zero = false;
        } else {
            let mut t0 = get_unary_0_33(gb);
            if gb.bits_left() < 0 {
                return (0, true);
            }
            if t0 == 16 {
                let t2 = get_unary_0_33(gb);
                if t2 < 2 {
                    if gb.bits_left() < 0 {
                        return (0, true);
                    }
                    t0 += t2;
                } else {
                    if t2 >= 32 || gb.bits_left() < t2 - 1 {
                        return (0, true);
                    }
                    t0 += gb.get_bits_le(t2 - 1) as i32 | (1 << (t2 - 1));
                }
            }
            if self.one {
                self.one = (t0 & 1) != 0;
                t = (t0 >> 1) + 1;
            } else {
                self.one = (t0 & 1) != 0;
                t = t0 >> 1;
            }
            self.zero = !self.one;
        }

        if self.hybrid && channel == 0 {
            if self.update_error_limit().is_err() {
                return (0, true);
            }
        }

        let error_limit = self.ch[channel].error_limit;
        let (mut base, mut add): (u32, u32);
        {
            let c = &mut self.ch[channel];
            if t == 0 {
                base = 0;
                add = c.get_med(0) as u32 - 1;
                c.dec_med(0);
            } else if t == 1 {
                base = c.get_med(0) as u32;
                add = c.get_med(1) as u32 - 1;
                c.inc_med(0);
                c.dec_med(1);
            } else if t == 2 {
                base = c.get_med(0) as u32 + c.get_med(1) as u32;
                add = c.get_med(2) as u32 - 1;
                c.inc_med(0);
                c.inc_med(1);
                c.dec_med(2);
            } else {
                base = c.get_med(0) as u32 + c.get_med(1) as u32 + c.get_med(2) as u32 * (t as u32 - 2);
                add = c.get_med(2) as u32 - 1;
                c.inc_med(0);
                c.inc_med(1);
                c.inc_med(2);
            }
        }
        let ret: i32;
        if error_limit == 0 {
            ret = (base + get_tail(gb, add)) as i32;
            if gb.bits_left() <= 0 {
                return (0, true);
            }
        } else {
            let mut mid = (base * 2 + add + 1) >> 1;
            while add > error_limit as u32 {
                if gb.bits_left() <= 0 {
                    return (0, true);
                }
                if gb.get_bits_le(1) != 0 {
                    add -= mid - base;
                    base = mid;
                } else {
                    add = mid - base - 1;
                }
                mid = (base * 2 + add + 1) >> 1;
            }
            ret = mid as i32;
        }
        let sign = gb.get_bits_le(1);
        if self.hybrid_bitrate {
            let c = &mut self.ch[channel];
            c.slow_level += wp_log2(ret as u32) - level_decay(c.slow_level);
        }
        let _ = &mut base;
        let _ = &mut add;
        (if sign != 0 { !ret } else { ret }, false)
    }

    fn get_value_integer(&self, crc: &mut u32, gb_extra: &mut Option<GetBitContext>, mut s_val: i32) -> i32 {
        if self.extra_bits != 0 {
            s_val = s_val.wrapping_mul(1 << self.extra_bits);
            if self.got_extra_bits {
                if let Some(gx) = gb_extra.as_mut() {
                    if gx.bits_left() >= self.extra_bits {
                        let bits = gx.get_bits_le(self.extra_bits);
                        s_val |= bits as i32;
                        *crc = crc.wrapping_mul(9)
                            .wrapping_add(((s_val as u32) & 0xffff).wrapping_mul(3))
                            .wrapping_add((s_val as u32) >> 16);
                    }
                }
            }
        }
        let mut bit = ((s_val as u32) & (self.and_mask as u32)) | (self.or_mask as u32);
        bit = (((s_val as u32).wrapping_add(bit)) << self.shift).wrapping_sub(bit);
        let mut bit_i = bit as i32;
        if self.hybrid {
            bit_i = bit_i.clamp(self.hybrid_minclip, self.hybrid_maxclip);
        }
        bit_i << self.post_shift
    }

    fn get_value_float(&self, crc: &mut u32, gb_extra: &mut Option<GetBitContext>, mut s_val: i32) -> f32 {
        let mut sign: u32 = 0;
        let mut exp = self.float_max_exp;
        if self.got_extra_bits {
            let max_bits = 33;
            let left_bits = gb_extra.as_ref().map(|g| g.bits_left()).unwrap_or(0);
            if left_bits + 8 * 64 < max_bits {
                return 0.0;
            }
        }
        if s_val != 0 {
            s_val = ((s_val as u32).wrapping_mul(1u32 << self.float_shift)) as i32;
            sign = (s_val < 0) as u32;
            if sign != 0 {
                s_val = (s_val as u32).wrapping_neg() as i32;
            }
            let su = s_val as u32;
            if su >= 0x100_0000 {
                if self.got_extra_bits {
                    if let Some(gx) = gb_extra.as_mut() {
                        if gx.get_bits_le(1) != 0 {
                            s_val = gx.get_bits_le(23) as i32;
                        } else {
                            s_val = 0;
                        }
                    }
                } else {
                    s_val = 0;
                }
                exp = 255;
            } else if exp != 0 {
                let mut shift = 23 - av_log2(su);
                exp = self.float_max_exp;
                if exp <= shift {
                    shift = exp - 1;
                    exp -= 1;
                }
                exp -= shift;
                if shift != 0 {
                    let mut sv = ((su << shift) as i32) ;
                    if (self.float_flag & 0x01) != 0
                        || (self.got_extra_bits
                            && (self.float_flag & 0x02) != 0
                            && gb_extra.as_mut().map(|g| g.get_bits_le(1) != 0).unwrap_or(false))
                    {
                        sv |= (1 << shift) - 1;
                    } else if self.got_extra_bits && (self.float_flag & 0x04) != 0 {
                        if let Some(gx) = gb_extra.as_mut() {
                            sv |= gx.get_bits_le(shift) as i32;
                        }
                    }
                    s_val = sv;
                }
            } else {
                exp = self.float_max_exp;
            }
            s_val &= 0x7f_ffff;
        } else {
            sign = 0;
            exp = 0;
            if self.got_extra_bits && (self.float_flag & 0x08) != 0 {
                if let Some(gx) = gb_extra.as_mut() {
                    if gx.get_bits_le(1) != 0 {
                        s_val = gx.get_bits_le(23) as i32;
                        if self.float_max_exp >= 25 {
                            exp = gx.get_bits_le(8) as i32;
                        }
                        sign = gx.get_bits_le(1);
                    } else if (self.float_flag & 0x10) != 0 {
                        sign = gx.get_bits_le(1);
                    }
                }
            }
        }
        *crc = crc.wrapping_mul(27)
            .wrapping_add((s_val as u32).wrapping_mul(9))
            .wrapping_add((exp as u32).wrapping_mul(3))
            .wrapping_add(sign);
        let u = (sign << 31) | ((exp as u32) << 23) | (s_val as u32 & 0x7f_ffff);
        f32::from_bits(u)
    }
}

// ---- unpack loops (wv_unpack_mono / wv_unpack_stereo) ----

fn apply_weight(weight: i32, a: i32) -> i32 {
    ((weight as i64 * a as i64 + 512) >> 10) as i32
}
fn apply_weight_s16p(weight: i32, a: i32) -> i32 {
    let v = (weight as u32).wrapping_mul(a as u32).wrapping_add(512) as i32;
    (v >> 10) as u32 as i32
}

fn update_weight_clip(weight: &mut i32, delta: i32, samples: i32, inp: i32) {
    if samples != 0 && inp != 0 {
        if (samples ^ inp) < 0 {
            *weight -= delta;
            if *weight < -1024 {
                *weight = -1024;
            }
        } else {
            *weight += delta;
            if *weight > 1024 {
                *weight = 1024;
            }
        }
    }
}

enum SampleOut {
    S16(Vec<i16>),
    S32(Vec<i32>),
    F32(Vec<f32>),
}

fn store_sample(out: &mut SampleOut, idx: usize, val_i: i32, val_f: f32) {
    match out {
        SampleOut::S16(v) => v[idx] = val_i as i16,
        SampleOut::S32(v) => v[idx] = val_i,
        SampleOut::F32(v) => v[idx] = val_f,
    }
}

impl FrameCtx {

    fn unpack_mono(
        &mut self,
        gb: &mut GetBitContext,
        gb_extra: &mut Option<GetBitContext>,
        out: &mut SampleOut,
        is_s16p: bool,
    ) -> Result<(), i32> {
        self.one = false;
        self.zero = false;
        self.zeroes = 0;
        let mut count = 0usize;
        let mut pos = 0usize;
        let mut crc: u32 = 0xFFFF_FFFF;
        let mut crc_extra: u32 = 0xFFFF_FFFF;
        let mut last = false;
        loop {
            let (mut t_val, lf) = self.get_value(gb, 0);
            last = lf;
            let mut s_val = 0i32;
            if last {
                break;
            }
            for i in 0..self.terms {
                let decorr = &mut self.decorr[i];
                let t = decorr.value;
                let a_val: i32;
                let j: usize;
                if t > 8 {
                    if t & 1 != 0 {
                        a_val = (2u32.wrapping_mul(decorr.samples_a[0] as u32))
                            .wrapping_sub(decorr.samples_a[1] as u32) as i32;
                    } else {
                        a_val = (((3u32.wrapping_mul(decorr.samples_a[0] as u32))
                            .wrapping_sub(decorr.samples_a[1] as u32)) as i32) >> 1;
                    }
                    decorr.samples_a[1] = decorr.samples_a[0];
                    j = 0;
                } else {
                    a_val = decorr.samples_a[pos];
                    j = (pos as i32 + t).rem_euclid(8) as usize;
                }
                let w = if is_s16p {
                    t_val.wrapping_add(apply_weight_s16p(decorr.weight_a, a_val))
                } else {
                    t_val.wrapping_add(apply_weight(decorr.weight_a, a_val))
                };
                if a_val != 0 && t_val != 0 {
                    decorr.weight_a -= ((((t_val ^ a_val) >> 30) & 2) - 1) * decorr.delta;
                }
                decorr.samples_a[j] = w;
                t_val = w;
                s_val = w;
            }
            pos = (pos + 1) & 7;
            crc = crc.wrapping_mul(3).wrapping_add(s_val as u32);
            match out {
                SampleOut::F32(_) => {
                    let v = self.get_value_float(&mut crc_extra, gb_extra, s_val);
                    store_sample(out, count, 0, v);
                }
                _ => {
                    let v = self.get_value_integer(&mut crc_extra, gb_extra, s_val);
                    store_sample(out, count, v, 0.0);
                }
            }
            count += 1;
            if last || count >= self.samples as usize {
                break;
            }
        }
        if crc != self.crc_expected {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.got_extra_bits && crc_extra != self.crc_extra_expected {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }

    fn unpack_stereo(
        &mut self,
        gb: &mut GetBitContext,
        gb_extra: &mut Option<GetBitContext>,
        out_l: &mut SampleOut,
        out_r: &mut SampleOut,
        is_s16p: bool,
    ) -> Result<(), i32> {
        self.one = false;
        self.zero = false;
        self.zeroes = 0;
        let mut count = 0usize;
        let mut pos = 0usize;
        let mut crc: u32 = 0xFFFF_FFFF;
        let mut crc_extra: u32 = 0xFFFF_FFFF;
        let mut last = false;
        loop {
            let (mut l_val, lf) = self.get_value(gb, 0);
            last = lf;
            if last {
                break;
            }
            let (mut r_val, lf2) = self.get_value(gb, 1);
            last = lf2;
            if last {
                break;
            }
            for i in 0..self.terms {
                let decorr = &mut self.decorr[i];
                let t = decorr.value;
                if t > 0 {
                    let (a_val, b_val, j): (i32, i32, usize);
                    if t > 8 {
                        if t & 1 != 0 {
                            a_val = (2u32.wrapping_mul(decorr.samples_a[0] as u32))
                                .wrapping_sub(decorr.samples_a[1] as u32) as i32;
                            b_val = (2u32.wrapping_mul(decorr.samples_b[0] as u32))
                                .wrapping_sub(decorr.samples_b[1] as u32) as i32;
                        } else {
                            a_val = (((3u32.wrapping_mul(decorr.samples_a[0] as u32))
                                .wrapping_sub(decorr.samples_a[1] as u32)) as i32) >> 1;
                            b_val = (((3u32.wrapping_mul(decorr.samples_b[0] as u32))
                                .wrapping_sub(decorr.samples_b[1] as u32)) as i32) >> 1;
                        }
                        decorr.samples_a[1] = decorr.samples_a[0];
                        decorr.samples_b[1] = decorr.samples_b[0];
                        j = 0;
                    } else {
                        a_val = decorr.samples_a[pos];
                        b_val = decorr.samples_b[pos];
                        j = (pos as i32 + t).rem_euclid(8) as usize;
                    }
                    let l2 = if is_s16p {
                        l_val.wrapping_add(apply_weight_s16p(decorr.weight_a, a_val))
                    } else {
                        l_val.wrapping_add(apply_weight(decorr.weight_a, a_val))
                    };
                    let r2 = if is_s16p {
                        r_val.wrapping_add(apply_weight_s16p(decorr.weight_b, b_val))
                    } else {
                        r_val.wrapping_add(apply_weight(decorr.weight_b, b_val))
                    };
                    if a_val != 0 && l_val != 0 {
                        decorr.weight_a -= ((((l_val ^ a_val) >> 30) & 2) - 1) * decorr.delta;
                    }
                    if b_val != 0 && r_val != 0 {
                        decorr.weight_b -= ((((r_val ^ b_val) >> 30) & 2) - 1) * decorr.delta;
                    }
                    decorr.samples_a[j] = l2;
                    decorr.samples_b[j] = r2;
                    l_val = l2;
                    r_val = r2;
                } else if t == -1 {
                    let sa0 = decorr.samples_a[0];
                    let l2 = if is_s16p {
                        l_val.wrapping_add(apply_weight_s16p(decorr.weight_a, sa0))
                    } else {
                        l_val.wrapping_add(apply_weight(decorr.weight_a, sa0))
                    };
                    update_weight_clip(&mut decorr.weight_a, decorr.delta, sa0, l_val);
                    l_val = l2;
                    let r2 = if is_s16p {
                        r_val.wrapping_add(apply_weight_s16p(decorr.weight_b, l2))
                    } else {
                        r_val.wrapping_add(apply_weight(decorr.weight_b, l2))
                    };
                    update_weight_clip(&mut decorr.weight_b, decorr.delta, l2, r_val);
                    r_val = r2;
                    decorr.samples_a[0] = r_val;
                } else {
                    let sb0 = decorr.samples_b[0];
                    let r2_first = if is_s16p {
                        r_val.wrapping_add(apply_weight_s16p(decorr.weight_b, sb0))
                    } else {
                        r_val.wrapping_add(apply_weight(decorr.weight_b, sb0))
                    };
                    update_weight_clip(&mut decorr.weight_b, decorr.delta, sb0, r_val);
                    r_val = r2_first;
                    let mut r2 = r_val;
                    if t == -3 {
                        r2 = decorr.samples_a[0];
                        decorr.samples_a[0] = r_val;
                    }
                    let l2 = if is_s16p {
                        l_val.wrapping_add(apply_weight_s16p(decorr.weight_a, r2))
                    } else {
                        l_val.wrapping_add(apply_weight(decorr.weight_a, r2))
                    };
                    update_weight_clip(&mut decorr.weight_a, decorr.delta, r2, l_val);
                    l_val = l2;
                    decorr.samples_b[0] = l_val;
                }
            }
            if is_s16p && (l_val as i64).abs() + (r_val as i64).abs() > (1 << 19) {
                return Err(AVERROR_INVALIDDATA);
            }
            pos = (pos + 1) & 7;
            if self.joint {
                r_val = r_val.wrapping_sub(l_val >> 1);
                l_val = l_val.wrapping_add(r_val);
            }
            crc = crc.wrapping_mul(3).wrapping_add(l_val as u32);
            crc = crc.wrapping_mul(3).wrapping_add(r_val as u32);
            let is_float = matches!(out_l, SampleOut::F32(_));
            if is_float {
                let vl = self.get_value_float(&mut crc_extra, gb_extra, l_val);
                let vr = self.get_value_float(&mut crc_extra, gb_extra, r_val);
                store_sample(out_l, count, 0, vl);
                store_sample(out_r, count, 0, vr);
            } else {
                let vl = self.get_value_integer(&mut crc_extra, gb_extra, l_val);
                let vr = self.get_value_integer(&mut crc_extra, gb_extra, r_val);
                store_sample(out_l, count, vl, 0.0);
                store_sample(out_r, count, vr, 0.0);
            }
            count += 1;
            if last || count >= self.samples as usize {
                break;
            }
        }
        if crc != self.crc_expected {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.got_extra_bits && crc_extra != self.crc_extra_expected {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(())
    }
}

// ---- block parsing (wavpack_decode_block) ----

const WP_IDF_MASK: u8 = 0x3F;
const WP_IDF_ODD: u8 = 0x40;
const WP_IDF_LONG: u8 = 0x80;

const WP_ID_DECTERMS: u8 = 2;
const WP_ID_DECWEIGHTS: u8 = 3;
const WP_ID_DECSAMPLES: u8 = 4;
const WP_ID_ENTROPY: u8 = 5;
const WP_ID_HYBRID: u8 = 6;
const WP_ID_FLOATINFO: u8 = 8;
const WP_ID_INT32INFO: u8 = 9;
const WP_ID_DATA: u8 = 10;
const WP_ID_EXTRABITS: u8 = 12;
const WP_ID_CHANINFO: u8 = 13;
const WP_ID_DSD_DATA: u8 = 14;
const WP_ID_SAMPLE_RATE: u8 = 0x27;

fn default_layout_mask(channels: i32) -> u64 {
    // av_channel_layout_default (native order masks)
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x33,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x13F,
        8 => 0x63F,
        _ => 0,
    }
}

pub struct WavpackDecoder {
    queue: std::collections::VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    // per-packet assembly state (upstream WavpackContext)
    ctx_samples: i32,
    ch_offset: i32,
    nb_channels: i32,
    sample_rate: i32,
    sample_fmt: i32,
    layout_mask: u64,
    extradata_version: u16,
    leftover: Vec<u8>,
}

impl Default for WavpackDecoder {
    fn default() -> Self {
        Self {
            queue: std::collections::VecDeque::new(),
            flushed: false,
            opened: false,
            ctx_samples: 0,
            ch_offset: 0,
            nb_channels: 0,
            sample_rate: 0,
            sample_fmt: -1,
            layout_mask: 0,
            extradata_version: 0,
            leftover: Vec::new(),
        }
    }
}

impl WavpackDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_block(
        &mut self,
        buf: &[u8],
        planes: &mut Vec<Vec<u8>>,
        plane_fmt: &mut i32,
    ) -> Result<bool, i32> {
        // returns Ok(true) when this block initialized the frame header state
        let mut s = FrameCtx::default();
        let mut gb = ByteReader::new(buf);
        s.samples = gb.get_le32() as i32;
        if s.samples != self.ctx_samples {
            return Err(AVERROR_INVALIDDATA);
        }
        s.frame_flags = gb.get_le32();
        if s.frame_flags & WV_DSD_DATA != 0 {
            return Err(AVERROR_INVALIDDATA); // DSD unsupported (documented)
        }
        let sample_fmt = if s.frame_flags & WV_FLOAT_DATA != 0 {
            rustmpeg_util::AV_SAMPLE_FMT_FLTP
        } else if (s.frame_flags & 0x03) <= 1 {
            rustmpeg_util::AV_SAMPLE_FMT_S16P
        } else {
            rustmpeg_util::AV_SAMPLE_FMT_S32P
        };
        if self.ch_offset != 0 && self.sample_fmt != sample_fmt {
            return Err(AVERROR_INVALIDDATA);
        }
        let init_frame = self.ch_offset == 0;
        if init_frame {
            *plane_fmt = sample_fmt;
            self.sample_fmt = sample_fmt;
        }
        let bpp = rustmpeg_util::av_get_bytes_per_sample(sample_fmt);
        let orig_bpp = (((s.frame_flags & 0x03) + 1) << 3) as i32;
        let multiblock = (s.frame_flags & WV_SINGLE_BLOCK) != WV_SINGLE_BLOCK;
        s.stereo = s.frame_flags & WV_MONO == 0;
        s.stereo_in = if s.frame_flags & WV_FALSE_STEREO != 0 { false } else { s.stereo };
        s.joint = s.frame_flags & WV_JOINT_STEREO != 0;
        s.hybrid = s.frame_flags & WV_HYBRID_MODE != 0;
        s.hybrid_bitrate = s.frame_flags & WV_HYBRID_BITRATE != 0;
        s.post_shift = bpp * 8 - orig_bpp + ((s.frame_flags >> 13) & 0x1f) as i32;
        if s.post_shift < 0 || s.post_shift > 31 {
            return Err(AVERROR_INVALIDDATA);
        }
        s.hybrid_maxclip = (((1i64 << (orig_bpp - 1)) - 1) as u32) as i32;
        s.hybrid_minclip = (0u32.wrapping_sub(1) << (orig_bpp - 1)) as i32;
        s.crc_expected = gb.get_le32();

        let mut got_terms = false;
        let mut got_weights = false;
        let mut got_samples = false;
        let mut got_entropy = false;
        let mut got_pcm = false;
        let mut got_float = false;
        let mut got_hybrid = false;
        let mut chan: i32 = 0;
        let mut chmask: u64 = 0;
        let mut sample_rate_custom: i32 = 0;
        let mut gb_pcm: Option<GetBitContext> = None;
        let mut gb_extra: Option<GetBitContext> = None;

        while gb.left() > 0 {
            let id = gb.get_u8();
            let mut size = gb.get_u8() as i32;
            if id & WP_IDF_LONG != 0 {
                size |= (gb.get_le16() as i32) << 8;
            }
            size <<= 1;
            let ssize = size;
            if id & WP_IDF_ODD != 0 {
                size -= 1;
            }
            if size < 0 {
                break;
            }
            if gb.left() < ssize as usize {
                break;
            }
            let body_start = gb.pos;
            match id & WP_IDF_MASK {
                WP_ID_DECTERMS => {
                    if size > MAX_TERMS as i32 {
                        s.terms = 0;
                        gb.skip(ssize as usize);
                        continue;
                    }
                    s.terms = size as usize;
                    for i in 0..s.terms {
                        let val = gb.get_u8();
                        s.decorr[s.terms - i - 1].value = (val & 0x1F) as i32 - 5;
                        s.decorr[s.terms - i - 1].delta = (val >> 5) as i32;
                    }
                    got_terms = true;
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_DECWEIGHTS => {
                    if !got_terms {
                        gb.pos = body_start + ssize as usize;
                        continue;
                    }
                    let weights = (size >> (s.stereo_in as u32)) as usize;
                    if weights > MAX_TERMS || weights > s.terms {
                        gb.skip(ssize as usize);
                        continue;
                    }
                    for i in 0..weights {
                        let t = gb.get_u8() as i8 as i32;
                        let idx = s.terms - i - 1;
                        s.decorr[idx].weight_a = t * 8;
                        if s.decorr[idx].weight_a > 0 {
                            s.decorr[idx].weight_a += (s.decorr[idx].weight_a + 64) >> 7;
                        }
                        if s.stereo_in {
                            let t2 = gb.get_u8() as i8 as i32;
                            s.decorr[idx].weight_b = t2 * 8;
                            if s.decorr[idx].weight_b > 0 {
                                s.decorr[idx].weight_b += (s.decorr[idx].weight_b + 64) >> 7;
                            }
                        }
                    }
                    got_weights = true;
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_DECSAMPLES => {
                    if !got_terms {
                        gb.pos = body_start + ssize as usize;
                        continue;
                    }
                    let mut t = 0i32;
                    let mut i = s.terms as i32 - 1;
                    while i >= 0 && t < size {
                        let idx = i as usize;
                        let v = s.decorr[idx].value;
                        if v > 8 {
                            s.decorr[idx].samples_a[0] = wp_exp2(gb.get_le16() as i16 as i32);
                            s.decorr[idx].samples_a[1] = wp_exp2(gb.get_le16() as i16 as i32);
                            if s.stereo_in {
                                s.decorr[idx].samples_b[0] = wp_exp2(gb.get_le16() as i16 as i32);
                                s.decorr[idx].samples_b[1] = wp_exp2(gb.get_le16() as i16 as i32);
                                t += 4;
                            }
                            t += 4;
                        } else if v < 0 {
                            s.decorr[idx].samples_a[0] = wp_exp2(gb.get_le16() as i16 as i32);
                            s.decorr[idx].samples_b[0] = wp_exp2(gb.get_le16() as i16 as i32);
                            t += 4;
                        } else {
                            for j in 0..v as usize {
                                s.decorr[idx].samples_a[j] = wp_exp2(gb.get_le16() as i16 as i32);
                                if s.stereo_in {
                                    s.decorr[idx].samples_b[j] = wp_exp2(gb.get_le16() as i16 as i32);
                                }
                            }
                            t += v * 2 * (s.stereo_in as i32 + 1);
                        }
                        i -= 1;
                    }
                    got_samples = true;
                    gb.pos = body_start + ssize as usize;
                    let _ = t;
                }
                WP_ID_ENTROPY => {
                    if size != 6 * (s.stereo_in as i32 + 1) {
                        gb.skip(ssize as usize);
                        continue;
                    }
                    for j in 0..=(s.stereo_in as usize) {
                        for i in 0..3 {
                            s.ch[j].median[i] = wp_exp2(gb.get_le16() as i16 as i32);
                        }
                    }
                    got_entropy = true;
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_HYBRID => {
                    let mut rem = size;
                    if s.hybrid_bitrate {
                        for i in 0..=(s.stereo_in as usize) {
                            s.ch[i].slow_level = wp_exp2(gb.get_le16() as i16 as i32);
                            rem -= 2;
                        }
                    }
                    for i in 0..=(s.stereo_in as usize) {
                        s.ch[i].bitrate_acc = (gb.get_le16() as u32) << 16;
                        rem -= 2;
                    }
                    if rem > 0 {
                        for i in 0..=(s.stereo_in as usize) {
                            s.ch[i].bitrate_delta = wp_exp2(gb.get_le16() as i16 as i32) as u32;
                        }
                    } else {
                        for i in 0..=(s.stereo_in as usize) {
                            s.ch[i].bitrate_delta = 0;
                        }
                    }
                    got_hybrid = true;
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_INT32INFO => {
                    if size != 4 {
                        gb.skip((ssize - 4).max(0) as usize);
                        continue;
                    }
                    let val0 = gb.get_u8();
                    let val1 = gb.get_u8();
                    let val2 = gb.get_u8();
                    let val3 = gb.get_u8();
                    if val0 > 30 {
                        gb.pos = body_start + ssize as usize;
                        continue;
                    }
                    s.extra_bits = val0 as i32;
                    if val1 != 0 {
                        s.shift = val1 as i32;
                    }
                    if val2 != 0 {
                        s.and_mask = 1;
                        s.or_mask = 1;
                        s.shift = val2 as i32;
                    }
                    if val3 != 0 {
                        s.and_mask = 1;
                        s.shift = val3 as i32;
                    }
                    if s.shift > 31 {
                        s.and_mask = 0;
                        s.or_mask = 0;
                        s.shift = 0;
                        gb.pos = body_start + ssize as usize;
                        continue;
                    }
                    if s.hybrid && bpp == 4 && s.post_shift < 8 && s.shift > 8 {
                        s.post_shift += 8;
                        s.shift -= 8;
                        s.hybrid_maxclip >>= 8;
                        s.hybrid_minclip >>= 8;
                    }
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_FLOATINFO => {
                    if size != 4 {
                        gb.skip(ssize as usize);
                        continue;
                    }
                    s.float_flag = gb.get_u8() as i32;
                    s.float_shift = gb.get_u8() as i32;
                    s.float_max_exp = gb.get_u8() as i32;
                    if s.float_shift > 31 {
                        s.float_shift = 0;
                        gb.pos = body_start + ssize as usize;
                        continue;
                    }
                    got_float = true;
                    gb.skip(1);
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_DATA => {
                    gb_pcm = Some(GetBitContext::init_get_bits(&buf[gb.pos..gb.pos + size as usize]));
                    gb.skip(size as usize);
                    got_pcm = true;
                }
                WP_ID_DSD_DATA => {
                    return Err(AVERROR_INVALIDDATA);
                }
                WP_ID_EXTRABITS => {
                    if size <= 4 {
                        gb.skip(size as usize);
                        continue;
                    }
                    let mut gx = GetBitContext::init_get_bits(&buf[gb.pos..gb.pos + size as usize]);
                    s.crc_extra_expected = gx.get_bits_le(32);
                    gb_extra = Some(gx);
                    gb.skip(size as usize);
                    s.got_extra_bits = true;
                }
                WP_ID_CHANINFO => {
                    if size <= 1 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    chan = gb.get_u8() as i32;
                    match size - 2 {
                        0 => chmask = gb.get_u8() as u64,
                        1 => chmask = gb.get_le16() as u64,
                        2 => chmask = gb.get_le24() as u64,
                        3 => chmask = gb.get_le32() as u64,
                        4 => {
                            gb.get_u8();
                            chan |= ((gb.get_u8() & 0xF) as i32) << 8;
                            chan += 1;
                            chmask = gb.get_le24() as u64;
                        }
                        5 => {
                            gb.get_u8();
                            chan |= ((gb.get_u8() & 0xF) as i32) << 8;
                            chan += 1;
                            chmask = gb.get_le32() as u64;
                        }
                        _ => {}
                    }
                    gb.pos = body_start + ssize as usize;
                }
                WP_ID_SAMPLE_RATE => {
                    if size != 3 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    sample_rate_custom = gb.get_le24() as i32;
                    gb.pos = body_start + ssize as usize;
                }
                _ => {
                    gb.skip(size.max(0) as usize);
                    gb.pos = body_start + ssize as usize;
                }
            }
            if id & WP_IDF_ODD != 0 {
                gb.skip(1);
            }
        }

        if got_pcm {
            if !got_terms || !got_weights || !got_samples || !got_entropy {
                return Err(AVERROR_INVALIDDATA);
            }
            if s.hybrid && !got_hybrid {
                return Err(AVERROR_INVALIDDATA);
            }
            if !got_float && sample_fmt == rustmpeg_util::AV_SAMPLE_FMT_FLTP {
                return Err(AVERROR_INVALIDDATA);
            }
            if s.got_extra_bits && sample_fmt != rustmpeg_util::AV_SAMPLE_FMT_FLTP {
                let left = gb_extra.as_ref().map(|g| g.bits_left()).unwrap_or(0);
                let wanted = s.samples * s.extra_bits << (s.stereo_in as u32);
                if left < wanted {
                    s.got_extra_bits = false;
                    gb_extra = None;
                }
            }
        }
        if !got_pcm {
            return Err(AVERROR_INVALIDDATA);
        }

        if init_frame {
            let sr_idx = ((s.frame_flags >> 23) & 0xf) as usize;
            let new_sr = if sr_idx == 0xf {
                if sample_rate_custom == 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                sample_rate_custom
            } else {
                WV_RATES[sr_idx]
            };
            if new_sr <= 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let (mask, nch) = if multiblock {
                if chmask != 0 {
                    let n = chmask.count_ones() as i32;
                    if chan != 0 && n != chan {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    (chmask, n)
                } else {
                    (default_layout_mask(chan), chan)
                }
            } else {
                let n = s.stereo as i32 + 1;
                (default_layout_mask(n), n)
            };
            self.layout_mask = mask;
            self.nb_channels = nch;
            self.sample_rate = new_sr;
        }

        if self.ch_offset + s.stereo as i32 >= self.nb_channels {
            return Err(if self.ch_offset == 0 { AVERROR_INVALIDDATA } else { 0 });
        }

        let nsamp = s.samples.max(0) as usize;
        let is_s16p = sample_fmt == rustmpeg_util::AV_SAMPLE_FMT_S16P;
        let mut gb_pcm = gb_pcm.unwrap();
        let base = self.ch_offset as usize;
        while planes.len() < base + if s.stereo { 2 } else { 1 } {
            planes.push(Vec::new());
        }
        let mk_out = |fmt: i32, n: usize| match fmt {
            rustmpeg_util::AV_SAMPLE_FMT_FLTP => SampleOut::F32(vec![0.0; n]),
            rustmpeg_util::AV_SAMPLE_FMT_S32P => SampleOut::S32(vec![0i32; n]),
            _ => SampleOut::S16(vec![0i16; n]),
        };
        if s.stereo_in {
            let mut ol = mk_out(sample_fmt, nsamp);
            let mut orr = mk_out(sample_fmt, nsamp);
            s.unpack_stereo(&mut gb_pcm, &mut gb_extra, &mut ol, &mut orr, is_s16p)?;
            push_plane(&mut planes[base], &ol);
            if s.stereo {
                push_plane(&mut planes[base + 1], &orr);
            }
        } else {
            let mut ol = mk_out(sample_fmt, nsamp);
            s.unpack_mono(&mut gb_pcm, &mut gb_extra, &mut ol, is_s16p)?;
            push_plane(&mut planes[base], &ol);
            if s.stereo {
                let right = planes[base].clone();
                planes[base + 1] = right;
            }
        }
        self.ch_offset += 1 + s.stereo as i32;
        Ok(init_frame)
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        if data.len() <= 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ctx_samples = i32::from_le_bytes(data[20..24].try_into().unwrap());
        let frame_flags = u32::from_le_bytes(data[24..28].try_into().unwrap());
        if self.ctx_samples <= 0 || self.ctx_samples > 150000 {
            return Err(AVERROR_INVALIDDATA);
        }
        if frame_flags & WV_DSD_DATA != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.ch_offset = 0;
        let mut planes: Vec<Vec<u8>> = Vec::new();
        let mut plane_fmt = -1i32;
        let mut buf = data;
        let mut any_init = false;
        while buf.len() > 32 {
            let frame_size = (u32::from_le_bytes(buf[4..8].try_into().unwrap()) as i32) - 12;
            if frame_size <= 0 || frame_size as usize > buf.len() - 20 {
                return Err(AVERROR_INVALIDDATA);
            }
            let block = &buf[20..20 + frame_size as usize];
            if self.decode_block(block, &mut planes, &mut plane_fmt)? {
                any_init = true;
            }
            buf = &buf[20 + frame_size as usize..];
        }
        if self.ch_offset != self.nb_channels {
            return Err(AVERROR_INVALIDDATA);
        }
        let _ = any_init;
        let fmt = if plane_fmt >= 0 { plane_fmt } else { self.sample_fmt };
        let mut frame = AVFrame::new();
        frame.format = fmt;
        frame.channels = self.nb_channels;
        frame.sample_rate = self.sample_rate;
        frame.nb_samples = self.ctx_samples;
        frame.width = self.ctx_samples;
        frame.height = self.ctx_samples;
        frame.time_base = AVRational::new(1, self.sample_rate.max(1));
        frame.channel_layout = self.layout_mask;
        for (c, plane) in planes.iter().enumerate().take(8) {
            frame.linesize[c] = plane.len() as i32;
            frame.buf[c] = Some(AVBuffer::from_bytes(plane));
        }
        self.queue.push_back(frame);
        Ok(())
    }
}

fn push_plane(dst: &mut Vec<u8>, src: &SampleOut) {
    match src {
        SampleOut::S16(v) => {
            for x in v {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        }
        SampleOut::S32(v) => {
            for x in v {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        }
        SampleOut::F32(v) => {
            for x in v {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

impl Decoder for WavpackDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.extradata.len() >= 2 {
            self.extradata_version = u16::from_le_bytes([par.extradata[0], par.extradata[1]]);
        }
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
                self.decode_packet(pkt.data())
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
        self.ch_offset = 0;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_WAVPACK
    }

    fn name(&self) -> &'static str {
        "wavpack"
    }
}
