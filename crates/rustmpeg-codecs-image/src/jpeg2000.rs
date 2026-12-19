//! JPEG 2000 decoder (Part 1 codestream) - ports of `libavcodec/jpeg2000dec.c`,
//! `jpeg2000.c`, `jpeg2000dwt.c`, `jpeg2000dsp.c` and `mqcdec.c`.
//!
//! Scope of this port:
//! - JP2 container box parsing (`jp2c`, `colr`, `cdef`, `pclr` detection) and
//!   raw `.j2k`/`.j2c` codestreams;
//! - main header markers SOC/SIZ/CAP/COD/COC/QCD/QCC/RGN/POC/SOT/SOD/EOC
//!   (TLM/PLM/PLT/CRG/COM/CPF are parsed and skipped);
//! - tile-part parsing (multiple tiles and tile-parts), tag trees, packet
//!   headers, all five progression orders (LRCP/RLCP/RPCL/PCRL/CPRL);
//! - MQ arithmetic decoder, EBCOT tier-1 (significance propagation,
//!   magnitude refinement, cleanup, vertical causal context, reset,
//!   terminate-all, bypass/raw segments, segmentation symbols);
//! - reversible 5/3 DWT, floating point 9/7 DWT and the integer 9/7 DWT;
//! - inverse MCT (RCT for 5/3, ICT for 9/7 / 9/7 int);
//! - DC level shift, subsampling and 8-bit packed GRAY8/RGB24 output plus
//!   planar YUV420P/YUV422P/YUV440P/YUV444P output.
//!
//! Unsupported (rejected with `AVERROR_PATCHWELCOME` / `AVERROR_INVALIDDATA`):
//! HTJ2K block coding (CAP/HT code-block styles, `jpeg2000htdec.c`),
//! >8-bit output pixel formats (GRAY16/RGB48/... are parsed but not
//! produced), PAL8 palettes, packed packet headers (PPM/PPT), more than 4
//! components, and image/tile offsets combined with a reduction factor.
//! `lowres`/`reduction_factor` is always 0 in this port.

#![allow(clippy::too_many_arguments)]

use rustmpeg_codec_core::codec_id::*;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::*;
use rustmpeg_util::*;
use std::collections::VecDeque;
use std::sync::OnceLock;

// ---------------------------------------------------------------------------
// Constants (jpeg2000.h)
// ---------------------------------------------------------------------------

const JPEG2000_SOC: u16 = 0xff4f;
const JPEG2000_CAP: u16 = 0xff50;
const JPEG2000_SIZ: u16 = 0xff51;
const JPEG2000_COD: u16 = 0xff52;
const JPEG2000_COC: u16 = 0xff53;
const JPEG2000_TLM: u16 = 0xff55;
const JPEG2000_PLM: u16 = 0xff57;
const JPEG2000_PLT: u16 = 0xff58;
const JPEG2000_CPF: u16 = 0xff59;
const JPEG2000_QCD: u16 = 0xff5c;
const JPEG2000_QCC: u16 = 0xff5d;
const JPEG2000_RGN: u16 = 0xff5e;
const JPEG2000_POC: u16 = 0xff5f;
const JPEG2000_PPM: u16 = 0xff60;
const JPEG2000_PPT: u16 = 0xff61;
const JPEG2000_CRG: u16 = 0xff63;
const JPEG2000_COM: u16 = 0xff64;
const JPEG2000_SOT: u16 = 0xff90;
const JPEG2000_SOP: u16 = 0xff91;
const JPEG2000_EPH: u16 = 0xff92;
const JPEG2000_SOD: u16 = 0xff93;
const JPEG2000_EOC: u16 = 0xffd9;

const JPEG2000_MAX_DECLEVELS: usize = 33;
const JPEG2000_MAX_RESLEVELS: usize = JPEG2000_MAX_DECLEVELS + 1;
const JPEG2000_MAX_PASSES: i32 = 100;

// quantization styles
const JPEG2000_QSTY_NONE: u8 = 0;
const JPEG2000_QSTY_SI: u8 = 1;
const JPEG2000_QSTY_SE: u8 = 2;

// T1 flags
pub(crate) const T1_SIG_N: i32 = 0x0001;
pub(crate) const T1_SIG_E: i32 = 0x0002;
pub(crate) const T1_SIG_W: i32 = 0x0004;
pub(crate) const T1_SIG_S: i32 = 0x0008;
pub(crate) const T1_SIG_NE: i32 = 0x0010;
pub(crate) const T1_SIG_NW: i32 = 0x0020;
pub(crate) const T1_SIG_SE: i32 = 0x0040;
pub(crate) const T1_SIG_SW: i32 = 0x0080;
pub(crate) const T1_SIG_NB: i32 = T1_SIG_N | T1_SIG_E | T1_SIG_S | T1_SIG_W | T1_SIG_NE | T1_SIG_NW | T1_SIG_SE | T1_SIG_SW;
pub(crate) const T1_SGN_N: i32 = 0x0100;
pub(crate) const T1_SGN_S: i32 = 0x0200;
pub(crate) const T1_SGN_W: i32 = 0x0400;
pub(crate) const T1_SGN_E: i32 = 0x0800;
pub(crate) const T1_VIS: i32 = 0x1000;
pub(crate) const T1_SIG: i32 = 0x2000;
pub(crate) const T1_REF: i32 = 0x4000;

// code-block coding styles
const CBLK_BYPASS: u8 = 0x01;
const CBLK_RESET: u8 = 0x02;
const CBLK_TERMALL: u8 = 0x04;
const CBLK_VSC: u8 = 0x08;
#[allow(dead_code)] // documented style bit; the decoder does not act on it
const CBLK_PREDTERM: u8 = 0x10;
const CBLK_SEGSYM: u8 = 0x20;

// coding styles
const CSTY_PREC: u8 = 0x01;
const CSTY_SOP: u8 = 0x02;
const CSTY_EPH: u8 = 0x04;

// Progression orders
const PGOD_LRCP: i32 = 0;
const PGOD_RLCP: i32 = 1;
const PGOD_RPCL: i32 = 2;
const PGOD_PCRL: i32 = 3;
const PGOD_CPRL: i32 = 4;

// MQ coder contexts
const MQC_CX_UNI: usize = 17;
const MQC_CX_RL: usize = 18;

// DWT types (jpeg2000dwt.h)
const FF_DWT97: u8 = 0;
const FF_DWT53: u8 = 1;
const FF_DWT97_INT: u8 = 2;

const DWT_MAX_DECLVLS: usize = 32;
const F_LFTG_K: f32 = 1.230_174_1;
const F_LFTG_X: f32 = 0.812_893_07;
const I_PRESHIFT: i32 = 8;
const I_LFTG_ALPHA_PRIME: i64 = 38413; // alpha - 1.0 in 16.16
const I_LFTG_BETA: i64 = 3472;
const I_LFTG_GAMMA: i64 = 57862;
const I_LFTG_DELTA: i64 = 29066;
const I_LFTG_K: i64 = 80621;
const I_LFTG_X: i64 = 53274;

// ---------------------------------------------------------------------------
// Small helpers (jpeg2000.h / libavutil)
// ---------------------------------------------------------------------------

#[inline]
fn ceildivpow2(a: i32, b: i32) -> i32 {
    // -((-(int64_t)a) >> b) with arithmetic shift.
    (-((-(a as i64)) >> b)) as i32
}

#[inline]
fn ceildiv(a: i32, b: i64) -> i32 {
    ((a as i64 + b - 1) / b) as i32
}

#[inline]
fn av_log2(v: i32) -> i32 {
    if v <= 0 {
        0
    } else {
        31 - (v as u32).leading_zeros() as i32
    }
}

#[inline]
fn av_clip(v: i64, min: i64, max: i64) -> i32 {
    if v < min {
        min as i32
    } else if v > max {
        max as i32
    } else {
        v as i32
    }
}

#[inline]
fn ffmin(a: i32, b: i32) -> i32 {
    if a < b { a } else { b }
}

#[inline]
fn ffmax(a: i32, b: i32) -> i32 {
    if a > b { a } else { b }
}

/// `RSHIFT` from libavutil/common.h (rounding shift, int64 variant).
#[inline]
fn rshift_i64(a: i64, b: i32) -> i64 {
    let half = (1i64 << b) >> 1;
    if a > 0 {
        (a + half) >> b
    } else {
        (a + half - 1) >> b
    }
}

// ---------------------------------------------------------------------------
// Byte reader (GetByteContext)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            end: data.len(),
        }
    }

    fn with_range(data: &'a [u8], start: usize, end: usize) -> Self {
        let end = end.min(data.len());
        let start = start.min(end);
        Self { data, pos: start, end }
    }

    fn bytes_left(&self) -> usize {
        self.end.saturating_sub(self.pos)
    }

    fn tell(&self) -> usize {
        self.pos
    }

    fn seek(&mut self, p: usize) {
        self.pos = p.min(self.end);
    }

    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.end);
    }

    fn get_u8(&mut self) -> u8 {
        if self.pos < self.end {
            let v = self.data[self.pos];
            self.pos += 1;
            v
        } else {
            0
        }
    }

    fn peek_u8(&self) -> u8 {
        if self.pos < self.end {
            self.data[self.pos]
        } else {
            0
        }
    }

    fn get_be16(&mut self) -> u16 {
        (u16::from(self.get_u8()) << 8) | u16::from(self.get_u8())
    }

    fn get_be32(&mut self) -> u32 {
        (u32::from(self.get_be16()) << 16) | u32::from(self.get_be16())
    }

    fn peek_be16(&self) -> u16 {
        let mut c = *self;
        c.get_be16()
    }

    fn peek_be32(&self) -> u32 {
        let mut c = *self;
        c.get_be32()
    }

    fn get_bytes(&mut self, n: usize) -> &'a [u8] {
        let n = n.min(self.bytes_left());
        let start = self.pos;
        self.pos += n;
        &self.data[start..start + n]
    }
}

// ---------------------------------------------------------------------------
// Packet header bit reader with JPEG 2000 bit stuffing (jpeg2000dec.c get_bits)
// ---------------------------------------------------------------------------

fn get_bits(g: &mut ByteReader, bit_index: &mut i32, n: i32) -> i32 {
    let mut res = 0i32;
    for _ in 0..n {
        res <<= 1;
        if *bit_index == 0 {
            *bit_index = 7 + i32::from(g.get_u8() != 0xff);
        }
        *bit_index -= 1;
        res |= i32::from((g.peek_u8() >> (*bit_index as u32)) & 1);
    }
    res
}

fn jpeg2000_flush(g: &mut ByteReader, bit_index: &mut i32) {
    if g.get_u8() == 0xff {
        g.skip(1);
    }
    *bit_index = 8;
}

// ---------------------------------------------------------------------------
// MQ arithmetic decoder (mqcdec.c + mqc.c tables)
// ---------------------------------------------------------------------------

const MQC_QE: [u16; 94] = [
    0x5601, 0x5601, 0x3401, 0x3401, 0x1801, 0x1801, 0x0ac1, 0x0ac1, 0x0521, 0x0521, 0x0221, 0x0221,
    0x5601, 0x5601, 0x5401, 0x5401, 0x4801, 0x4801, 0x3801, 0x3801, 0x3001, 0x3001, 0x2401, 0x2401,
    0x1c01, 0x1c01, 0x1601, 0x1601, 0x5601, 0x5601, 0x5401, 0x5401, 0x5101, 0x5101, 0x4801, 0x4801,
    0x3801, 0x3801, 0x3401, 0x3401, 0x3001, 0x3001, 0x2801, 0x2801, 0x2401, 0x2401, 0x2201, 0x2201,
    0x1c01, 0x1c01, 0x1801, 0x1801, 0x1601, 0x1601, 0x1401, 0x1401, 0x1201, 0x1201, 0x1101, 0x1101,
    0x0ac1, 0x0ac1, 0x09c1, 0x09c1, 0x08a1, 0x08a1, 0x0521, 0x0521, 0x0441, 0x0441, 0x02a1, 0x02a1,
    0x0221, 0x0221, 0x0141, 0x0141, 0x0111, 0x0111, 0x0085, 0x0085, 0x0049, 0x0049, 0x0025, 0x0025,
    0x0015, 0x0015, 0x0009, 0x0009, 0x0005, 0x0005, 0x0001, 0x0001, 0x5601, 0x5601,
];

const MQC_NLPS: [u8; 94] = [
    3, 2, 12, 13, 18, 19, 24, 25, 58, 59, 66, 67, 13, 12, 28, 29, 28, 29, 28, 29, 34, 35, 36, 37,
    40, 41, 42, 43, 29, 28, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 38, 39, 40, 41, 42, 43,
    44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67,
    68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 92, 93,
];

const MQC_NMPS: [u8; 94] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 76, 77, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    58, 59, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
    76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 90, 91, 92, 93,
];

#[derive(Clone)]
struct MqcState {
    data: Vec<u8>,
    bp: usize,
    a: u32,
    c: u32,
    cx_states: [u8; 19],
    raw: bool,
}

impl MqcState {
    fn new() -> Self {
        let mut s = Self {
            data: Vec::new(),
            bp: 0,
            a: 0,
            c: 0,
            cx_states: [0; 19],
            raw: false,
        };
        s.init_contexts();
        s
    }

    fn init_contexts(&mut self) {
        self.cx_states = [0; 19];
        self.cx_states[MQC_CX_UNI] = 2 * 46;
        self.cx_states[MQC_CX_RL] = 2 * 3;
        self.cx_states[0] = 2 * 4;
    }

    #[inline]
    fn byte_at(&self, i: usize) -> u8 {
        self.data.get(i).copied().unwrap_or(0)
    }

    fn bytein(&mut self) {
        if self.byte_at(self.bp) == 0xff {
            if self.byte_at(self.bp + 1) > 0x8f {
                self.c = self.c.wrapping_add(1);
            } else {
                self.bp += 1;
                let b = u32::from(self.byte_at(self.bp));
                self.c = self.c.wrapping_add(2).wrapping_add(0xfe00).wrapping_sub(b << 9);
            }
        } else {
            self.bp += 1;
            let b = u32::from(self.byte_at(self.bp));
            self.c = self.c.wrapping_add(1).wrapping_add(0xff00).wrapping_sub(b << 8);
        }
    }

    /// `ff_mqc_initdec`: copy code-block data (padded) and start at `offset`.
    fn initdec(&mut self, data: &[u8], offset: usize, raw: bool, reset: bool) {
        if reset {
            self.init_contexts();
        }
        self.data.clear();
        self.data.extend_from_slice(data);
        self.reinit_at(offset, raw);
    }

    /// Re-initialize at a termination boundary without touching contexts.
    fn reinit_at(&mut self, offset: usize, raw: bool) {
        self.raw = raw;
        self.bp = offset;
        self.c = (u32::from(self.byte_at(self.bp)) ^ 0xff) << 16;
        self.bytein();
        self.c = self.c.wrapping_shl(7);
        self.a = 0x8000;
    }

    fn exchange(&mut self, cx: usize, lps: bool) -> i32 {
        let qe = u32::from(MQC_QE[self.cx_states[cx] as usize]);
        let d;
        if (self.a < qe) ^ (!lps) {
            if lps {
                self.a = qe;
            }
            d = i32::from(self.cx_states[cx] & 1);
            self.cx_states[cx] = MQC_NMPS[self.cx_states[cx] as usize];
        } else {
            if lps {
                self.a = qe;
            }
            d = 1 - i32::from(self.cx_states[cx] & 1);
            self.cx_states[cx] = MQC_NLPS[self.cx_states[cx] as usize];
        }
        // RENORMD: ISO/IEC 15444-1:2002 C.3.3
        loop {
            if self.c & 0xff == 0 {
                self.c = self.c.wrapping_sub(0x100);
                self.bytein();
            }
            self.a = self.a.wrapping_add(self.a);
            self.c = self.c.wrapping_add(self.c);
            if self.a & 0x8000 != 0 {
                break;
            }
        }
        d
    }

    fn decode_bypass(&mut self) -> i32 {
        let bit = i32::from(self.c & 0x4000_0000 == 0);
        if self.c & 0xff == 0 {
            self.c = self.c.wrapping_sub(0x100);
            self.bytein();
        }
        self.c = self.c.wrapping_add(self.c);
        bit
    }

    fn decode(&mut self, cx: usize) -> i32 {
        if self.raw {
            return self.decode_bypass();
        }
        let qe = u32::from(MQC_QE[self.cx_states[cx] as usize]);
        self.a = self.a.wrapping_sub(qe);
        if (self.c >> 16) < self.a {
            if self.a & 0x8000 != 0 {
                i32::from(self.cx_states[cx] & 1)
            } else {
                self.exchange(cx, false)
            }
        } else {
            self.c = self.c.wrapping_sub(self.a.wrapping_shl(16));
            self.exchange(cx, true)
        }
    }
}

impl Default for MqcState {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tier-1 context lookups (jpeg2000.c)
// ---------------------------------------------------------------------------

struct Tier1Luts {
    sigctxno: [[u8; 4]; 256],
    sgnctxno: [[u8; 16]; 16],
    xorbit: [[u8; 16]; 16],
}

static TIER1_LUTS: OnceLock<Tier1Luts> = OnceLock::new();

pub(crate) fn getsigctxno(flag: i32, bandno: usize) -> u8 {
    let (mut h, mut v, d);
    h = i32::from(flag & T1_SIG_E != 0) + i32::from(flag & T1_SIG_W != 0);
    v = i32::from(flag & T1_SIG_N != 0) + i32::from(flag & T1_SIG_S != 0);
    d = i32::from(flag & T1_SIG_NE != 0)
        + i32::from(flag & T1_SIG_NW != 0)
        + i32::from(flag & T1_SIG_SE != 0)
        + i32::from(flag & T1_SIG_SW != 0);

    if bandno < 3 {
        if bandno == 1 {
            std::mem::swap(&mut h, &mut v);
        }
        if h == 2 {
            return 8;
        }
        if h == 1 {
            if v >= 1 {
                return 7;
            }
            if d >= 1 {
                return 6;
            }
            return 5;
        }
        if v == 2 {
            return 4;
        }
        if v == 1 {
            return 3;
        }
        if d >= 2 {
            return 2;
        }
        if d == 1 {
            return 1;
        }
    } else {
        if d >= 3 {
            return 8;
        }
        if d == 2 {
            return if h + v >= 1 { 7 } else { 6 };
        }
        if d == 1 {
            if h + v >= 2 {
                return 5;
            }
            if h + v == 1 {
                return 4;
            }
            return 3;
        }
        if h + v >= 2 {
            return 2;
        }
        if h + v == 1 {
            return 1;
        }
    }
    0
}

const CONTRIBTAB: [[i32; 3]; 3] = [[0, -1, 1], [-1, -1, 0], [1, 0, 1]];
const CTXLBLTAB: [[i32; 3]; 3] = [[13, 12, 11], [10, 9, 10], [11, 12, 13]];
const XORBITTAB: [[i32; 3]; 3] = [[1, 1, 1], [1, 0, 0], [0, 0, 0]];

pub(crate) fn getsgnctxno(flag: i32) -> (u8, u8) {
    let hx = if flag & T1_SIG_E != 0 {
        if flag & T1_SGN_E != 0 { 1 } else { 2 }
    } else {
        0
    };
    let wx = if flag & T1_SIG_W != 0 {
        if flag & T1_SGN_W != 0 { 1 } else { 2 }
    } else {
        0
    };
    let sx = if flag & T1_SIG_S != 0 {
        if flag & T1_SGN_S != 0 { 1 } else { 2 }
    } else {
        0
    };
    let nx = if flag & T1_SIG_N != 0 {
        if flag & T1_SGN_N != 0 { 1 } else { 2 }
    } else {
        0
    };
    let hcontrib = CONTRIBTAB[hx][wx] + 1;
    let vcontrib = CONTRIBTAB[sx][nx] + 1;
    (
        CTXLBLTAB[hcontrib as usize][vcontrib as usize] as u8,
        XORBITTAB[hcontrib as usize][vcontrib as usize] as u8,
    )
}

fn tier1_luts() -> &'static Tier1Luts {
    TIER1_LUTS.get_or_init(|| {
        let mut l = Tier1Luts {
            sigctxno: [[0; 4]; 256],
            sgnctxno: [[0; 16]; 16],
            xorbit: [[0; 16]; 16],
        };
        for i in 0..256 {
            for j in 0..4 {
                l.sigctxno[i][j] = getsigctxno(i as i32, j);
            }
        }
        for i in 0..16 {
            for j in 0..16 {
                let (c, x) = getsgnctxno(i as i32 + ((j as i32) << 8));
                l.sgnctxno[i][j] = c;
                l.xorbit[i][j] = x;
            }
        }
        l
    })
}

#[inline]
pub(crate) fn getrefctxno(flag: i32) -> usize {
    const REFCTXNO_LUT: [[u8; 2]; 2] = [[14, 15], [16, 16]];
    REFCTXNO_LUT[((flag >> 14) & 1) as usize][usize::from(flag & 255 != 0)] as usize
}

// ---------------------------------------------------------------------------
// Tier-1 context and pass decoders (jpeg2000dec.c)
// ---------------------------------------------------------------------------

struct T1Context {
    data: Vec<u32>,
    flags: Vec<i32>,
    mqc: MqcState,
    stride: i32,
}

impl T1Context {
    fn new(stride: i32, height: i32) -> Self {
        Self {
            data: vec![0u32; (stride * height) as usize],
            flags: vec![0i32; (stride * (height + 2)) as usize],
            mqc: MqcState::new(),
            stride,
        }
    }
}

fn set_significance(t1: &mut T1Context, x: i32, y: i32, negative: bool) {
    let x = x + 1;
    let y = y + 1;
    let stride = t1.stride;
    t1.flags[(y * stride + x) as usize] |= T1_SIG;
    if negative {
        t1.flags[(y * stride + x + 1) as usize] |= T1_SIG_W | T1_SGN_W;
        t1.flags[(y * stride + x - 1) as usize] |= T1_SIG_E | T1_SGN_E;
        t1.flags[((y + 1) * stride + x) as usize] |= T1_SIG_N | T1_SGN_N;
        t1.flags[((y - 1) * stride + x) as usize] |= T1_SIG_S | T1_SGN_S;
    } else {
        t1.flags[(y * stride + x + 1) as usize] |= T1_SIG_W;
        t1.flags[(y * stride + x - 1) as usize] |= T1_SIG_E;
        t1.flags[((y + 1) * stride + x) as usize] |= T1_SIG_N;
        t1.flags[((y - 1) * stride + x) as usize] |= T1_SIG_S;
    }
    t1.flags[((y + 1) * stride + x + 1) as usize] |= T1_SIG_NW;
    t1.flags[((y + 1) * stride + x - 1) as usize] |= T1_SIG_NE;
    t1.flags[((y - 1) * stride + x + 1) as usize] |= T1_SIG_SW;
    t1.flags[((y - 1) * stride + x - 1) as usize] |= T1_SIG_SE;
}

fn decode_sigpass(t1: &mut T1Context, width: i32, height: i32, bpno: i32, bandno: usize, vsc: bool) {
    let mask = (3u32.wrapping_shl(bpno as u32)) >> 1;
    let stride = t1.stride;
    let luts = tier1_luts();
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let mut y = y0;
            while y < height && y < y0 + 4 {
                let mut flags_mask: i32 = -1;
                if vsc && y == y0 + 3 {
                    flags_mask &= !(T1_SIG_S | T1_SIG_SW | T1_SIG_SE | T1_SGN_S);
                }
                let fi = ((y + 1) * stride + x + 1) as usize;
                let flag = t1.flags[fi];
                if (flag & T1_SIG_NB & flags_mask) != 0 && (flag & (T1_SIG | T1_VIS)) == 0 {
                    let ctx = luts.sigctxno[(flag & flags_mask & 255) as usize][bandno];
                    if t1.mqc.decode(ctx as usize) != 0 {
                        let (sctx, xorbit) = getsgnctxno(flag & flags_mask);
                        let d = t1.mqc.decode(sctx as usize);
                        let di = (y * stride + x) as usize;
                        if t1.mqc.raw {
                            t1.data[di] |= (d as u32) << 31;
                        } else {
                            t1.data[di] |= ((d ^ i32::from(xorbit)) as u32) << 31;
                        }
                        t1.data[di] |= mask;
                        let negative = t1.data[di] & 0x8000_0000 != 0;
                        set_significance(t1, x, y, negative);
                    }
                    t1.flags[fi] |= T1_VIS;
                }
                y += 1;
            }
        }
        y0 += 4;
    }
}

fn decode_refpass(t1: &mut T1Context, width: i32, height: i32, bpno: i32, vsc: bool) {
    let phalf: u32 = 1u32 << bpno;
    let stride = t1.stride;
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let mut y = y0;
            while y < height && y < y0 + 4 {
                let fi = ((y + 1) * stride + x + 1) as usize;
                if t1.flags[fi] & (T1_SIG | T1_VIS) == T1_SIG {
                    let flags_mask = if vsc && y == y0 + 3 {
                        !(T1_SIG_S | T1_SIG_SW | T1_SIG_SE | T1_SGN_S)
                    } else {
                        -1
                    };
                    let ctxno = getrefctxno(t1.flags[fi] & flags_mask);
                    let di = (y * stride + x) as usize;
                    t1.data[di] |= phalf >> 1;
                    if t1.mqc.decode(ctxno) != 0 {
                        t1.data[di] |= phalf;
                    } else {
                        t1.data[di] &= !phalf;
                    }
                    t1.flags[fi] |= T1_REF;
                }
                y += 1;
            }
        }
        y0 += 4;
    }
}

fn decode_clnpass(
    t1: &mut T1Context,
    width: i32,
    height: i32,
    bpno: i32,
    bandno: usize,
    seg_symbols: bool,
    vsc: bool,
) {
    let mask = (3u32.wrapping_shl(bpno as u32)) >> 1;
    let stride = t1.stride;
    let luts = tier1_luts();
    let mut y0 = 0;
    while y0 < height {
        for x in 0..width {
            let mut flags_mask: i32 = -1;
            if vsc {
                flags_mask &= !(T1_SIG_S | T1_SIG_SW | T1_SIG_SE | T1_SGN_S);
            }
            let f1 = ((y0 + 1) * stride + x + 1) as usize;
            let f2 = ((y0 + 2) * stride + x + 1) as usize;
            let f3 = ((y0 + 3) * stride + x + 1) as usize;
            let f4 = ((y0 + 4) * stride + x + 1) as usize;
            let mut runlen: i32;
            let mut dec: i32;
            if y0 + 3 < height
                && !((t1.flags[f1] & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (t1.flags[f2] & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (t1.flags[f3] & (T1_SIG_NB | T1_VIS | T1_SIG)) != 0
                    || (t1.flags[f4] & (T1_SIG_NB | T1_VIS | T1_SIG) & flags_mask) != 0)
            {
                if t1.mqc.decode(MQC_CX_RL) == 0 {
                    continue;
                }
                runlen = t1.mqc.decode(MQC_CX_UNI);
                runlen = (runlen << 1) | t1.mqc.decode(MQC_CX_UNI);
                dec = 1;
            } else {
                runlen = 0;
                dec = 0;
            }

            let mut y = y0 + runlen;
            while y < y0 + 4 && y < height {
                let mut fm: i32 = -1;
                if vsc && y == y0 + 3 {
                    fm &= !(T1_SIG_S | T1_SIG_SW | T1_SIG_SE | T1_SGN_S);
                }
                let fi = ((y + 1) * stride + x + 1) as usize;
                if dec == 0 && (t1.flags[fi] & (T1_SIG | T1_VIS)) == 0 {
                    let ctx = luts.sigctxno[(t1.flags[fi] & fm & 255) as usize][bandno];
                    dec = t1.mqc.decode(ctx as usize);
                }
                if dec != 0 {
                    let (ctxno, xorbit) = getsgnctxno(t1.flags[fi] & fm);
                    let d = t1.mqc.decode(ctxno as usize);
                    let di = (y * stride + x) as usize;
                    t1.data[di] |= ((d ^ i32::from(xorbit)) as u32) << 31;
                    t1.data[di] |= mask;
                    let negative = t1.data[di] & 0x8000_0000 != 0;
                    set_significance(t1, x, y, negative);
                }
                dec = 0;
                t1.flags[fi] &= !T1_VIS;
                y += 1;
            }
        }
        y0 += 4;
    }
    if seg_symbols {
        let mut val = t1.mqc.decode(MQC_CX_UNI);
        val = (val << 1) + t1.mqc.decode(MQC_CX_UNI);
        val = (val << 1) + t1.mqc.decode(MQC_CX_UNI);
        val = (val << 1) + t1.mqc.decode(MQC_CX_UNI);
        // C only logs on val != 0xa; the return value is not used.
        let _ = val;
    }
}

fn needs_termination(style: u8, passno: i32) -> i32 {
    let mut passno = passno;
    if style & CBLK_BYPASS != 0 {
        let typ = passno % 3;
        passno /= 3;
        if typ == 0 && passno > 2 {
            return 2;
        }
        if typ == 2 && passno > 2 {
            return 1;
        }
        if style & CBLK_TERMALL != 0 {
            return if passno > 2 { 2 } else { 1 };
        }
    }
    if style & CBLK_TERMALL != 0 {
        return 1;
    }
    0
}

// ---------------------------------------------------------------------------
// Tier-1 code-block decoding (decode_cblk)
// ---------------------------------------------------------------------------

fn decode_cblk(
    codsty: &CodingStyle,
    t1: &mut T1Context,
    cblk: &mut Cblk,
    width: i32,
    height: i32,
    bandpos: usize,
    roi_shift: u8,
    m_b: i32,
) -> Result<i32, i32> {
    if cblk.modes & 0x40 != 0 {
        // HTJ2K code-block: the whole tier-1 decode is jpeg2000htdec.c.
        let mut p = crate::jpeg2000ht::HtParams {
            data: &mut t1.data,
            flags: &mut t1.flags,
            stride: t1.stride,
            cblk_data: &mut cblk.data,
            cblk_length: cblk.length,
            npasses: cblk.npasses,
            zbp: cblk.zbp,
            pass_lengths: cblk.pass_lengths,
            modes: cblk.modes,
            width,
            height,
            m_b,
            roi_shift,
        };
        return crate::jpeg2000ht::ff_jpeg2000_decode_htj2k(&mut p);
    }

    let stride = t1.stride;
    t1.data[..(stride * height) as usize].fill(0);

    // No compressed data: nothing to do.
    if cblk.length == 0 {
        return Ok(0);
    }

    t1.flags[..(stride * (height + 2)) as usize].fill(0);

    if cblk.data.len() < cblk.length + 4 {
        cblk.data.resize(cblk.length + 4, 0);
    }
    cblk.data[cblk.length] = 0xff;
    cblk.data[cblk.length + 1] = 0xff;

    let mut passno = i32::from(cblk.npasses);
    let mut pass_t = 2i32;
    let mut bpno = i32::from(cblk.nonzerobits) - 1 + 31 - m_b - 1 - i32::from(roi_shift);
    let mut pass_cnt = 0i32;
    let vsc = codsty.cblk_style & CBLK_VSC != 0;
    let mut term_cnt = 0usize;

    t1.mqc.initdec(&cblk.data, 0, false, true);

    while passno > 0 {
        passno -= 1;
        if !(-1..=29).contains(&bpno) {
            return Err(AVERROR_INVALIDDATA);
        }
        match pass_t {
            0 => decode_sigpass(t1, width, height, bpno + 1, bandpos, vsc),
            1 => decode_refpass(t1, width, height, bpno + 1, vsc),
            _ => decode_clnpass(
                t1,
                width,
                height,
                bpno + 1,
                bandpos,
                codsty.cblk_style & CBLK_SEGSYM != 0,
                vsc,
            ),
        }
        if codsty.cblk_style & CBLK_RESET != 0 {
            t1.mqc.init_contexts();
        }

        if passno > 0 {
            let coder_type = needs_termination(codsty.cblk_style, pass_cnt);
            if coder_type != 0 {
                if term_cnt >= cblk.nb_terminations as usize {
                    return Err(AVERROR_INVALIDDATA);
                }
                term_cnt += 1;
                let off = cblk
                    .data_start
                    .get(term_cnt)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize;
                t1.mqc.reinit_at(off, coder_type == 2);
            }
        }

        pass_t += 1;
        if pass_t == 3 {
            bpno -= 1;
            pass_t = 0;
        }
        pass_cnt += 1;
    }

    // Reconstruct the sample values: sign-magnitude with binary point at
    // 31 - M_b, ROI shift applied to non-ROI coefficients.
    for y in 0..height {
        for x in 0..width {
            let n = (x + y * stride) as usize;
            let val = t1.data[n];
            let sign = val & 0x8000_0000;
            let mut v = val & 0x7fff_ffff;
            let mask: u32 = ((u32::MAX as i64) >> (m_b + 1)) as u32;
            if roi_shift != 0 && (v & !mask) == 0 {
                v = v.wrapping_shl(u32::from(roi_shift));
            }
            t1.data[n] = v | sign;
        }
    }
    Ok(1)
}

// ---------------------------------------------------------------------------
// Discrete wavelet transform (jpeg2000dwt.c)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DwtContext {
    linelen: [[i32; 2]; DWT_MAX_DECLVLS],
    mods: [[u8; 2]; DWT_MAX_DECLVLS],
    ndeclevels: u8,
    typ: u8,
    i_linebuf: Vec<i32>,
    f_linebuf: Vec<f32>,
}

impl DwtContext {
    fn new() -> Self {
        Self {
            linelen: [[0; 2]; DWT_MAX_DECLVLS],
            mods: [[0; 2]; DWT_MAX_DECLVLS],
            ndeclevels: 0,
            typ: 0,
            i_linebuf: Vec::new(),
            f_linebuf: Vec::new(),
        }
    }

    fn init(&mut self, border: [[i32; 2]; 2], decomp_levels: i32, typ: u8) -> Result<(), i32> {
        self.ndeclevels = decomp_levels as u8;
        self.typ = typ;
        let mut b = border;
        let maxlen = ffmax(b[0][1] - b[0][0], b[1][1] - b[1][0]) as usize;
        let mut lev = decomp_levels;
        loop {
            lev -= 1;
            if lev < 0 {
                break;
            }
            for i in 0..2 {
                self.linelen[lev as usize][i] = b[i][1] - b[i][0];
                self.mods[lev as usize][i] = (b[i][0] & 1) as u8;
                for j in 0..2 {
                    b[i][j] = (b[i][j] + 1) >> 1;
                }
            }
        }
        self.i_linebuf = vec![0i32; maxlen + 12];
        self.f_linebuf = vec![0f32; maxlen + 12];
        Ok(())
    }

    fn decode_int(&mut self, t: &mut [i32]) {
        if self.ndeclevels == 0 {
            return;
        }
        match self.typ {
            FF_DWT53 => self.decode53(t),
            _ => self.decode97_int(t),
        }
    }

    fn decode_float(&mut self, t: &mut [f32]) {
        if self.ndeclevels == 0 {
            return;
        }
        self.decode97_float(t);
    }

    fn decode53(&mut self, t: &mut [i32]) {
        let w = self.linelen[self.ndeclevels as usize - 1][0] as usize;
        let mut line = std::mem::take(&mut self.i_linebuf);
        for lev in 0..self.ndeclevels as usize {
            let lh = self.linelen[lev][0];
            let lv = self.linelen[lev][1];
            let mh = i32::from(self.mods[lev][0]);
            let mv = i32::from(self.mods[lev][1]);

            // HOR_SD
            let lb = 3 + mh;
            for lp in 0..lv {
                let mut j = 0i32;
                let mut i = mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d53(&mut line, 3, mh, mh + lh);
                for i in 0..lh {
                    t[w * lp as usize + i as usize] = line[(lb + i) as usize];
                }
            }

            // VER_SD
            let lb = 3 + mv;
            for lp in 0..lh {
                let mut j = 0i32;
                let mut i = mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d53(&mut line, 3, mv, mv + lv);
                for i in 0..lv {
                    t[w * i as usize + lp as usize] = line[(lb + i) as usize];
                }
            }
        }
        self.i_linebuf = line;
    }

    fn decode97_int(&mut self, t: &mut [i32]) {
        let w = self.linelen[self.ndeclevels as usize - 1][0] as usize;
        let h = self.linelen[self.ndeclevels as usize - 1][1] as usize;
        let mut line = std::mem::take(&mut self.i_linebuf);
        for lev in 0..self.ndeclevels as usize {
            let lh = self.linelen[lev][0];
            let lv = self.linelen[lev][1];
            let mh = i32::from(self.mods[lev][0]);
            let mv = i32::from(self.mods[lev][1]);

            // HOR_SD
            let lb = 5 + mh;
            for lp in 0..lv {
                let mut j = 0i32;
                let mut i = mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d97_int(&mut line, 5, mh, mh + lh);
                for i in 0..lh {
                    t[w * lp as usize + i as usize] = line[(lb + i) as usize];
                }
            }

            // VER_SD
            let lb = 5 + mv;
            for lp in 0..lh {
                let mut j = 0i32;
                let mut i = mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d97_int(&mut line, 5, mv, mv + lv);
                for i in 0..lv {
                    t[w * i as usize + lp as usize] = line[(lb + i) as usize];
                }
            }
        }
        for i in 0..w * h {
            t[i] = ((t[i] as i64 + ((1i64 << I_PRESHIFT) >> 1)) >> I_PRESHIFT) as i32;
        }
        self.i_linebuf = line;
    }

    fn decode97_float(&mut self, t: &mut [f32]) {
        let w = self.linelen[self.ndeclevels as usize - 1][0] as usize;
        let mut line = std::mem::take(&mut self.f_linebuf);
        for lev in 0..self.ndeclevels as usize {
            let lh = self.linelen[lev][0];
            let lv = self.linelen[lev][1];
            let mh = i32::from(self.mods[lev][0]);
            let mv = i32::from(self.mods[lev][1]);

            // HOR_SD
            let lb = 5 + mh;
            for lp in 0..lv {
                let mut j = 0i32;
                let mut i = mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mh;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + j as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d97_float(&mut line, 5, mh, mh + lh);
                for i in 0..lh {
                    t[w * lp as usize + i as usize] = line[(lb + i) as usize];
                }
            }

            // VER_SD
            let lb = 5 + mv;
            for lp in 0..lh {
                let mut j = 0i32;
                let mut i = mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mv;
                while i < lv {
                    line[(lb + i) as usize] = t[w * j as usize + lp as usize];
                    i += 2;
                    j += 1;
                }
                sr_1d97_float(&mut line, 5, mv, mv + lv);
                for i in 0..lv {
                    t[w * i as usize + lp as usize] = line[(lb + i) as usize];
                }
            }
        }
        self.f_linebuf = line;
    }
}

fn extend53(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
    buf[(o + i0 - 1) as usize] = buf[(o + i0 + 1) as usize];
    buf[(o + i1) as usize] = buf[(o + i1 - 2) as usize];
    buf[(o + i0 - 2) as usize] = buf[(o + i0 + 2) as usize];
    buf[(o + i1 + 1) as usize] = buf[(o + i1 - 3) as usize];
}

fn sr_1d53(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let idx = (o + 1) as usize;
            buf[idx] = (buf[idx] as i32) >> 1;
        }
        return;
    }

    extend53(buf, o, i0, i1);

    let mut i = i0 >> 1;
    while i < (i1 >> 1) + 1 {
        let idx = (o + 2 * i) as usize;
        let sum = (buf[idx - 1] as u32)
            .wrapping_add(buf[idx + 1] as u32)
            .wrapping_add(2);
        buf[idx] = (buf[idx] as u32).wrapping_sub(((sum as i32) >> 2) as u32) as i32;
        i += 1;
    }
    let mut i = i0 >> 1;
    while i < (i1 >> 1) {
        let idx = (o + 2 * i + 1) as usize;
        let sum = (buf[idx - 1] as u32).wrapping_add(buf[idx + 1] as u32);
        buf[idx] = (buf[idx] as u32).wrapping_add(((sum as i32) >> 1) as u32) as i32;
        i += 1;
    }
}

fn extend97_int(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
    for i in 1..=4 {
        buf[(o + i0 - i) as usize] = buf[(o + i0 + i) as usize];
        buf[(o + i1 + i - 1) as usize] = buf[(o + i1 - i - 1) as usize];
    }
}

fn sr_1d97_int(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let idx = (o + 1) as usize;
            buf[idx] = ((buf[idx] as i64 * I_LFTG_K + (1 << 16)) >> 17) as i32;
        } else {
            let idx = o as usize;
            buf[idx] = ((buf[idx] as i64 * I_LFTG_X + (1 << 15)) >> 16) as i32;
        }
        return;
    }

    extend97_int(buf, o, i0, i1);

    let mut i = (i0 >> 1) - 1;
    while i < (i1 >> 1) + 2 {
        let idx = (o + 2 * i) as usize;
        let rhs = (I_LFTG_DELTA * (buf[idx - 1] as i64 + buf[idx + 1] as i64) + (1 << 15)) >> 16;
        buf[idx] = buf[idx].wrapping_sub(rhs as i32);
        i += 1;
    }
    let mut i = (i0 >> 1) - 1;
    while i < (i1 >> 1) + 1 {
        let idx = (o + 2 * i + 1) as usize;
        let rhs = (I_LFTG_GAMMA * (buf[idx - 1] as i64 + buf[idx + 1] as i64) + (1 << 15)) >> 16;
        buf[idx] = buf[idx].wrapping_sub(rhs as i32);
        i += 1;
    }
    let mut i = i0 >> 1;
    while i < (i1 >> 1) + 1 {
        let idx = (o + 2 * i) as usize;
        let rhs = (I_LFTG_BETA * (buf[idx - 1] as i64 + buf[idx + 1] as i64) + (1 << 15)) >> 16;
        buf[idx] = buf[idx].wrapping_add(rhs as i32);
        i += 1;
    }
    let mut i = i0 >> 1;
    while i < (i1 >> 1) {
        let idx = (o + 2 * i + 1) as usize;
        let sum = buf[idx - 1] as i64 + buf[idx + 1] as i64;
        buf[idx] = buf[idx].wrapping_add(sum as i32);
        buf[idx] = buf[idx].wrapping_add(((I_LFTG_ALPHA_PRIME * sum + (1 << 15)) >> 16) as i32);
        i += 1;
    }
}

fn extend97_float(buf: &mut [f32], o: i32, i0: i32, i1: i32) {
    for i in 1..=4 {
        buf[(o + i0 - i) as usize] = buf[(o + i0 + i) as usize];
        buf[(o + i1 + i - 1) as usize] = buf[(o + i1 - i - 1) as usize];
    }
}

fn sr_1d97_float(buf: &mut [f32], o: i32, i0: i32, i1: i32) {
    if i1 <= i0 + 1 {
        if i0 == 1 {
            let idx = (o + 1) as usize;
            buf[idx] *= F_LFTG_K / 2.0;
        } else {
            let idx = o as usize;
            buf[idx] *= F_LFTG_X;
        }
        return;
    }

    extend97_float(buf, o, i0, i1);

    let mut i = (i0 >> 1) - 1;
    while i < (i1 >> 1) + 2 {
        let idx = (o + 2 * i) as usize;
        buf[idx] -= F_LFTG_DELTA * (buf[idx - 1] + buf[idx + 1]);
        i += 1;
    }
    let mut i = (i0 >> 1) - 1;
    while i < (i1 >> 1) + 1 {
        let idx = (o + 2 * i + 1) as usize;
        buf[idx] -= F_LFTG_GAMMA * (buf[idx - 1] + buf[idx + 1]);
        i += 1;
    }
    let mut i = i0 >> 1;
    while i < (i1 >> 1) + 1 {
        let idx = (o + 2 * i) as usize;
        buf[idx] += F_LFTG_BETA * (buf[idx - 1] + buf[idx + 1]);
        i += 1;
    }
    let mut i = i0 >> 1;
    while i < (i1 >> 1) {
        let idx = (o + 2 * i + 1) as usize;
        buf[idx] += F_LFTG_ALPHA * (buf[idx - 1] + buf[idx + 1]);
        i += 1;
    }
}

const F_LFTG_ALPHA: f32 = 1.586134342059924;
const F_LFTG_BETA: f32 = 0.052980118572961;
const F_LFTG_GAMMA: f32 = 0.882911075530934;
const F_LFTG_DELTA: f32 = 0.443506852043971;

impl Default for DwtContext {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Codestream structures (jpeg2000.h)
// ---------------------------------------------------------------------------

const HAD_COC: u8 = 0x01;
const HAD_QCC: u8 = 0x02;
const MAX_POCS: usize = 32;

#[derive(Clone)]
struct CodingStyle {
    nreslevels: u8,
    nreslevels2decode: u8,
    log2_cblk_width: u8,
    log2_cblk_height: u8,
    transform: u8,
    csty: u8,
    nlayers: u16,
    mct: u8,
    cblk_style: u8,
    prog_order: u8,
    log2_prec_widths: [u8; JPEG2000_MAX_RESLEVELS],
    log2_prec_heights: [u8; JPEG2000_MAX_RESLEVELS],
    init: bool,
}

impl Default for CodingStyle {
    fn default() -> Self {
        Self {
            nreslevels: 0,
            nreslevels2decode: 0,
            log2_cblk_width: 0,
            log2_cblk_height: 0,
            transform: 0,
            csty: 0,
            nlayers: 0,
            mct: 0,
            cblk_style: 0,
            prog_order: 0,
            log2_prec_widths: [0; JPEG2000_MAX_RESLEVELS],
            log2_prec_heights: [0; JPEG2000_MAX_RESLEVELS],
            init: false,
        }
    }
}

#[derive(Clone)]
struct QuantStyle {
    expn: [u8; JPEG2000_MAX_DECLEVELS * 3],
    mant: [u16; JPEG2000_MAX_DECLEVELS * 3],
    quantsty: u8,
    nguardbits: u8,
}

impl Default for QuantStyle {
    fn default() -> Self {
        Self {
            expn: [0; JPEG2000_MAX_DECLEVELS * 3],
            mant: [0; JPEG2000_MAX_DECLEVELS * 3],
            quantsty: 0,
            nguardbits: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct PocEntry {
    lye_poc: u16,
    cspoc: u16,
    cepoc: u16,
    rspoc: u8,
    repoc: u8,
    ppoc: u8,
}

#[derive(Clone)]
struct Poc {
    poc: [PocEntry; MAX_POCS],
    nb_poc: usize,
    is_default: bool,
}

impl Default for Poc {
    fn default() -> Self {
        Self {
            poc: [PocEntry::default(); MAX_POCS],
            nb_poc: 0,
            is_default: false,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct TgtNode {
    val: i32,
    #[allow(dead_code)] // mirrors the C node layout; the decoder never reads it
    temp_val: i32,
    vis: i32,
    parent: i32,
}

fn tag_tree_size(w0: i32, h0: i32) -> i32 {
    let mut w = w0;
    let mut h = h0;
    let mut res: i64 = 0;
    while w > 1 || h > 1 {
        res += i64::from(w) * i64::from(h);
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
    }
    (res + 1) as i32
}

fn tag_tree_init(w0: i32, h0: i32) -> Vec<TgtNode> {
    let mut w = w0;
    let mut h = h0;
    let size = tag_tree_size(w0, h0).max(1) as usize;
    let mut res = vec![TgtNode { parent: -1, ..TgtNode::default() }; size];
    let mut t = 0usize;
    while w > 1 || h > 1 {
        let pw = w;
        let ph = h;
        w = (w + 1) >> 1;
        h = (h + 1) >> 1;
        let t2 = t + (pw * ph) as usize;
        for i in 0..ph {
            for j in 0..pw {
                let idx = t + (i * pw + j) as usize;
                res[idx].parent = (t2 + ((i >> 1) * w + (j >> 1)) as usize) as i32;
            }
        }
        t = t2;
    }
    if let Some(n) = res.get_mut(t) {
        n.parent = -1;
    }
    res
}

fn tag_tree_decode(
    g: &mut ByteReader,
    bit_index: &mut i32,
    nodes: &mut [TgtNode],
    node: usize,
    threshold: i32,
) -> Result<i32, i32> {
    let mut stack: Vec<usize> = Vec::with_capacity(32);
    let mut n = node as i32;
    while n >= 0 {
        let idx = n as usize;
        if nodes.get(idx).is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        if nodes[idx].vis != 0 {
            break;
        }
        stack.push(idx);
        n = nodes[idx].parent;
    }
    let mut curval;
    if n >= 0 {
        curval = nodes[n as usize].val;
    } else {
        curval = match stack.last() {
            Some(&last) => nodes[last].val,
            None => return Err(AVERROR_INVALIDDATA),
        };
    }
    while curval < threshold && !stack.is_empty() {
        let sp = stack.pop().unwrap();
        if curval < nodes[sp].val {
            curval = nodes[sp].val;
        }
        while curval < threshold {
            let ret = get_bits(g, bit_index, 1);
            if ret > 0 {
                nodes[sp].vis += 1;
                break;
            } else if ret == 0 {
                curval += 1;
            } else {
                return Err(ret);
            }
        }
        nodes[sp].val = curval;
    }
    Ok(curval)
}

#[derive(Clone, Default)]
struct Cblk {
    npasses: u8,
    nonzerobits: u8,
    incl: bool,
    length: usize,
    lengthinc: Vec<u16>,
    nb_lengthinc: usize,
    lblock: u8,
    data: Vec<u8>,
    nb_terminations: i32,
    nb_terminationsinc: i32,
    data_start: Vec<i32>,
    modes: u8,
    coord: [[i32; 2]; 2],
    // HTJ2K-specific (jpeg2000.h Jpeg2000Cblk).
    zbp: i32,
    pass_lengths: [u32; 2],
    ht_plhd: u8,
}

#[derive(Clone, Default)]
struct Prec {
    nb_codeblocks_width: i32,
    nb_codeblocks_height: i32,
    zerobits: Vec<TgtNode>,
    cblkincl: Vec<TgtNode>,
    cblk: Vec<Cblk>,
    decoded_layers: i32,
    coord: [[i32; 2]; 2],
}

#[derive(Clone, Default)]
struct Band {
    coord: [[i32; 2]; 2],
    log2_cblk_width: i32,
    log2_cblk_height: i32,
    i_stepsize: i32,
    f_stepsize: f32,
    prec: Vec<Prec>,
}

#[derive(Clone, Default)]
struct ResLevel {
    nbands: u8,
    coord: [[i32; 2]; 2],
    num_precincts_x: i32,
    num_precincts_y: i32,
    log2_prec_width: u8,
    log2_prec_height: u8,
    band: Vec<Band>,
}

#[derive(Clone, Default)]
struct Component {
    reslevel: Vec<ResLevel>,
    dwt: DwtContext,
    f_data: Vec<f32>,
    i_data: Vec<i32>,
    coord: [[i32; 2]; 2],
    coord_o: [[i32; 2]; 2],
    roi_shift: u8,
}

#[derive(Clone, Copy, Default)]
struct TilePart {
    tile_index: u8,
    tp_end: usize,
    tpg_start: usize,
    tpg_end: usize,
}

#[derive(Clone)]
struct Tile {
    comp: Vec<Component>,
    properties: [u8; 4],
    codsty: [CodingStyle; 4],
    qntsty: [QuantStyle; 4],
    poc: Poc,
    tile_parts: Vec<TilePart>,
    tp_idx: usize,
    coord: [[i32; 2]; 2],
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            comp: Vec::new(),
            properties: [0; 4],
            codsty: std::array::from_fn(|_| CodingStyle::default()),
            qntsty: std::array::from_fn(|_| QuantStyle::default()),
            poc: Poc::default(),
            tile_parts: vec![TilePart::default(); 32],
            tp_idx: 0,
            coord: [[0; 2]; 2],
        }
    }
}

// ---------------------------------------------------------------------------
// Header parsing (jpeg2000dec.c)
// ---------------------------------------------------------------------------

fn get_cox(g: &mut ByteReader, c: &mut CodingStyle) -> Result<(), i32> {
    if g.bytes_left() < 5 {
        return Err(AVERROR_INVALIDDATA);
    }
    // nreslevels = number of decomposition levels + 1
    c.nreslevels = g.get_u8().wrapping_add(1);
    if c.nreslevels as usize >= JPEG2000_MAX_RESLEVELS {
        return Err(AVERROR_INVALIDDATA);
    }
    c.nreslevels2decode = c.nreslevels; // reduction_factor == 0

    c.log2_cblk_width = (g.get_u8() & 15) + 2;
    c.log2_cblk_height = (g.get_u8() & 15) + 2;
    if c.log2_cblk_width > 10
        || c.log2_cblk_height > 10
        || i32::from(c.log2_cblk_width) + i32::from(c.log2_cblk_height) > 12
    {
        return Err(AVERROR_INVALIDDATA);
    }

    c.cblk_style = g.get_u8();
    // HTJ2K code-block styles (bits 6-7, jpeg2000htdec.c) are decoded by the
    // HT tier-1 path; the VSC/SEGSYM/BYPASS bits keep their usual meaning.

    c.transform = g.get_u8();

    if c.csty & CSTY_PREC != 0 {
        for i in 0..c.nreslevels as usize {
            let byte = g.get_u8();
            c.log2_prec_widths[i] = byte & 0x0f;
            c.log2_prec_heights[i] = (byte >> 4) & 0x0f;
            if i > 0 && (c.log2_prec_widths[i] == 0 || c.log2_prec_heights[i] == 0) {
                return Err(AVERROR_INVALIDDATA);
            }
        }
    } else {
        c.log2_prec_widths = [15; JPEG2000_MAX_RESLEVELS];
        c.log2_prec_heights = [15; JPEG2000_MAX_RESLEVELS];
    }
    Ok(())
}

fn get_cod(
    g: &mut ByteReader,
    codsty: &mut [CodingStyle; 4],
    ncomponents: usize,
    properties: &mut [u8; 4],
) -> Result<(), i32> {
    if g.bytes_left() < 5 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut tmp = CodingStyle::default();
    tmp.csty = g.get_u8();
    tmp.prog_order = g.get_u8();
    tmp.nlayers = g.get_be16();
    tmp.mct = g.get_u8();

    if tmp.mct != 0 && ncomponents < 3 {
        return Err(AVERROR_INVALIDDATA);
    }

    get_cox(g, &mut tmp)?;
    tmp.init = true;
    for compno in 0..ncomponents {
        if properties[compno] & HAD_COC == 0 {
            codsty[compno] = tmp.clone();
        }
    }
    Ok(())
}

fn get_coc(
    g: &mut ByteReader,
    codsty: &mut [CodingStyle; 4],
    ncomponents: usize,
    properties: &mut [u8; 4],
) -> Result<(), i32> {
    if g.bytes_left() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let compno = g.get_u8() as usize;
    if compno >= ncomponents {
        return Err(AVERROR_INVALIDDATA);
    }
    let has_eph = codsty[compno].csty & CSTY_EPH;
    let has_sop = codsty[compno].csty & CSTY_SOP;
    codsty[compno].csty = g.get_u8();
    codsty[compno].csty |= has_eph;
    codsty[compno].csty |= has_sop;
    get_cox(g, &mut codsty[compno])?;
    properties[compno] |= HAD_COC;
    codsty[compno].init = true;
    Ok(())
}

fn get_qcx(g: &mut ByteReader, n: i32, q: &mut QuantStyle) -> Result<(), i32> {
    if g.bytes_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let x = g.get_u8();
    q.nguardbits = x >> 5;
    q.quantsty = x & 0x1f;

    if q.quantsty == JPEG2000_QSTY_NONE {
        let n = n - 3;
        if g.bytes_left() < n.max(0) as usize || n > (JPEG2000_MAX_DECLEVELS * 3) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..n.max(0) as usize {
            q.expn[i] = g.get_u8() >> 3;
        }
    } else if q.quantsty == JPEG2000_QSTY_SI {
        if g.bytes_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        let x = g.get_be16();
        q.expn[0] = (x >> 11) as u8;
        q.mant[0] = x & 0x7ff;
        for i in 1..JPEG2000_MAX_DECLEVELS * 3 {
            let curexpn = ffmax(0, i32::from(q.expn[0]) - ((i as i32 - 1) / 3));
            q.expn[i] = curexpn as u8;
            q.mant[i] = q.mant[0];
        }
    } else {
        let n = (n - 3) >> 1;
        if g.bytes_left() < (2 * n).max(0) as usize || n > (JPEG2000_MAX_DECLEVELS * 3) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..n.max(0) as usize {
            let x = g.get_be16();
            q.expn[i] = (x >> 11) as u8;
            q.mant[i] = x & 0x7ff;
        }
    }
    Ok(())
}

fn get_qcd(
    g: &mut ByteReader,
    n: i32,
    qntsty: &mut [QuantStyle; 4],
    ncomponents: usize,
    properties: &mut [u8; 4],
) -> Result<(), i32> {
    let mut tmp = QuantStyle::default();
    get_qcx(g, n, &mut tmp)?;
    for compno in 0..ncomponents {
        if properties[compno] & HAD_QCC == 0 {
            qntsty[compno] = tmp.clone();
        }
    }
    Ok(())
}

fn get_qcc(
    g: &mut ByteReader,
    n: i32,
    qntsty: &mut [QuantStyle; 4],
    ncomponents: usize,
    properties: &mut [u8; 4],
) -> Result<(), i32> {
    if g.bytes_left() < 1 {
        return Err(AVERROR_INVALIDDATA);
    }
    let compno = g.get_u8() as usize;
    if compno >= ncomponents {
        return Err(AVERROR_INVALIDDATA);
    }
    properties[compno] |= HAD_QCC;
    get_qcx(g, n - 1, &mut qntsty[compno])
}

fn get_poc(g: &mut ByteReader, size: i32, p: &mut Poc, ncomponents: usize) -> Result<(), i32> {
    let elem_size = if ncomponents <= 257 { 7 } else { 9 };
    if g.bytes_left() < 5 || size < 2 + elem_size {
        return Err(AVERROR_INVALIDDATA);
    }
    if elem_size > 7 {
        return Err(AVERROR_PATCHWELCOME);
    }
    let mut tmp = Poc::default();
    tmp.nb_poc = ((size - 2) / elem_size) as usize;
    if tmp.nb_poc > MAX_POCS {
        return Err(AVERROR_PATCHWELCOME);
    }
    for i in 0..tmp.nb_poc {
        let mut e = PocEntry::default();
        e.rspoc = g.get_u8();
        e.cspoc = u16::from(g.get_u8());
        e.lye_poc = g.get_be16();
        e.repoc = g.get_u8();
        e.cepoc = u16::from(g.get_u8());
        e.ppoc = g.get_u8();
        if e.cepoc == 0 {
            e.cepoc = 256;
        }
        if e.cepoc as usize > ncomponents {
            e.cepoc = ncomponents as u16;
        }
        if e.rspoc >= e.repoc
            || e.repoc > 33
            || e.cspoc >= e.cepoc
            || e.cepoc as usize > ncomponents
            || e.lye_poc == 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        tmp.poc[i] = e;
    }
    if p.nb_poc == 0 || p.is_default {
        *p = tmp;
    } else {
        if p.nb_poc + tmp.nb_poc > MAX_POCS {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..tmp.nb_poc {
            p.poc[p.nb_poc + i] = tmp.poc[i];
        }
        p.nb_poc += tmp.nb_poc;
    }
    p.is_default = false;
    Ok(())
}

struct Jp2Context<'a> {
    data: &'a [u8],
    g: ByteReader<'a>,
    width: i32,
    height: i32,
    image_offset_x: i32,
    image_offset_y: i32,
    tile_offset_x: i32,
    tile_offset_y: i32,
    cbps: [u8; 4],
    sgnd: [u8; 4],
    cdx: [i32; 4],
    cdy: [i32; 4],
    precision: i32,
    ncomponents: usize,
    colour_space: u32,
    cdef: [i32; 4],
    pal8: bool,
    tile_width: i32,
    tile_height: i32,
    num_xtiles: u32,
    num_ytiles: u32,
    codsty: [CodingStyle; 4],
    qntsty: [QuantStyle; 4],
    poc: Poc,
    properties: [u8; 4],
    roi_shift: [u8; 4],
    bit_index: i32,
    curtileno: i32,
    tile: Vec<Tile>,
    pix_fmt: i32,
    dimx: i32,
    dimy: i32,
    // CAP marker state (jpeg2000dec.c: isHT / Ccap15_* / HT_B).
    is_ht: bool,
    ccap15_b14_15: u8,
    ccap15_b12: bool,
    ccap15_b11: bool,
    ccap15_b05: bool,
    ht_b: i32,
}

impl<'a> Jp2Context<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            g: ByteReader::new(data),
            width: 0,
            height: 0,
            image_offset_x: 0,
            image_offset_y: 0,
            tile_offset_x: 0,
            tile_offset_y: 0,
            cbps: [0; 4],
            sgnd: [0; 4],
            cdx: [0; 4],
            cdy: [0; 4],
            precision: 0,
            ncomponents: 0,
            colour_space: 0,
            cdef: [-1; 4],
            pal8: false,
            tile_width: 0,
            tile_height: 0,
            num_xtiles: 0,
            num_ytiles: 0,
            codsty: std::array::from_fn(|_| CodingStyle::default()),
            qntsty: std::array::from_fn(|_| QuantStyle::default()),
            poc: Poc::default(),
            properties: [0; 4],
            roi_shift: [0; 4],
            bit_index: 8,
            curtileno: -1,
            tile: Vec::new(),
            pix_fmt: -1,
            dimx: 0,
            dimy: 0,
            is_ht: false,
            ccap15_b14_15: 0,
            ccap15_b12: false,
            ccap15_b11: false,
            ccap15_b05: false,
            ht_b: 0,
        }
    }

    /// `jp2_find_codestream`: locate `jp2c` in a JP2 box tree, collecting
    /// `colr`/`cdef`/`pclr` metadata on the way.
    fn jp2_find_codestream(&mut self) -> Result<bool, i32> {
        const JP2_CODESTREAM: u32 = 0x6A70_3263;
        const JP2_HEADER: u32 = 0x6A70_3268;
        let mut search_range = 10;

        while search_range > 0 && self.g.bytes_left() >= 8 {
            let mut atom_size = self.g.get_be32();
            let atom = self.g.get_be32();
            let atom_end: u64;
            if atom_size == 1 {
                if self.g.get_be32() != 0 {
                    return Ok(false);
                }
                atom_size = self.g.get_be32();
                if atom_size < 16
                    || self.g.tell() as i64 + i64::from(atom_size) - 16 > i64::from(i32::MAX)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                atom_end = self.g.tell() as u64 + u64::from(atom_size) - 16;
            } else {
                if atom_size < 8
                    || self.g.tell() as i64 + i64::from(atom_size) - 8 > i64::from(i32::MAX)
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                atom_end = self.g.tell() as u64 + u64::from(atom_size) - 8;
            }

            if atom == JP2_CODESTREAM {
                return Ok(true);
            }

            if (self.g.bytes_left() as u64) < u64::from(atom_size) || atom_end < u64::from(atom_size)
            {
                return Ok(false);
            }

            if atom == JP2_HEADER && atom_size >= 16 {
                loop {
                    if self.g.bytes_left() < 8 {
                        break;
                    }
                    let mut atom2_size = self.g.get_be32();
                    let atom2 = self.g.get_be32();
                    let atom2_end = self.g.tell() as u64 + u64::from(atom2_size) - 8;
                    if atom2_size < 8 || atom2_end > atom_end || atom2_end < u64::from(atom2_size)
                    {
                        break;
                    }
                    atom2_size -= 8;
                    if atom2 == JP2_CODESTREAM {
                        return Ok(true);
                    } else if atom2 == u32::from_be_bytes(*b"colr") && atom2_size >= 7 {
                        let method = self.g.get_u8();
                        self.g.skip(2);
                        if method == 1 {
                            self.colour_space = self.g.get_be32();
                        }
                    } else if atom2 == u32::from_be_bytes(*b"cdef") && atom2_size >= 2 {
                        let n = self.g.get_be16();
                        for _ in 0..n {
                            let cn = self.g.get_be16();
                            let _typ = self.g.get_be16();
                            let asoc = self.g.get_be16();
                            if cn < 4 && asoc < 4 {
                                self.cdef[cn as usize] = i32::from(asoc);
                            }
                        }
                    } else if atom2 == u32::from_be_bytes(*b"pclr") && atom2_size >= 6 {
                        let colour_count = self.g.get_be16();
                        let colour_channels = self.g.get_u8();
                        let d0 = (self.g.get_u8() & 0x7f) + 1;
                        let d1 = (self.g.get_u8() & 0x7f) + 1;
                        let d2 = (self.g.get_u8() & 0x7f) + 1;
                        if colour_count > 256
                            || colour_channels != 3
                            || d0 > 16
                            || d1 > 16
                            || d2 > 16
                        {
                            // unknown palette: skip box
                        } else {
                            self.pal8 = true;
                        }
                    } else if atom2 == u32::from_be_bytes(*b"res ") && atom2_size >= 18 {
                        self.g.skip(4);
                        let resx = self.g.get_be32();
                        if resx == u32::from_be_bytes(*b"resc")
                            || resx == u32::from_be_bytes(*b"resd")
                        {
                            self.g.skip(10);
                        }
                    }
                    self.g.seek(atom2_end.min(self.data.len() as u64) as usize);
                    if atom_end.saturating_sub(atom2_end) < 8 {
                        break;
                    }
                }
            } else {
                search_range -= 1;
            }
            self.g.seek(atom_end.min(self.data.len() as u64) as usize);
        }
        Ok(false)
    }

    /// `get_siz`: image and tile geometry, component subsampling, pix_fmt.
    fn get_siz(&mut self) -> Result<(), i32> {
        if self.g.bytes_left() < 36 {
            return Err(AVERROR_INVALIDDATA);
        }
        let _profile = self.g.get_be16(); // Rsiz
        let width = self.g.get_be32() as i32;
        let height = self.g.get_be32() as i32;
        let image_offset_x = self.g.get_be32() as i32;
        let image_offset_y = self.g.get_be32() as i32;
        let tile_width = self.g.get_be32() as i32;
        let tile_height = self.g.get_be32() as i32;
        let tile_offset_x = self.g.get_be32() as i32;
        let tile_offset_y = self.g.get_be32() as i32;
        let ncomponents = self.g.get_be16() as usize;

        if width <= 0 || height <= 0 || width > 32768 || height > 32768 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if i64::from(width) * i64::from(height) > (1 << 28) {
            return Err(AVERROR_PATCHWELCOME);
        }
        if ncomponents == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if ncomponents > 4 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if tile_offset_x < 0
            || tile_offset_y < 0
            || image_offset_x < tile_offset_x
            || image_offset_y < tile_offset_y
            || i64::from(tile_width) + i64::from(tile_offset_x) <= i64::from(image_offset_x)
            || i64::from(tile_height) + i64::from(tile_offset_y) <= i64::from(image_offset_y)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if image_offset_x >= width || image_offset_y >= height {
            return Err(AVERROR_INVALIDDATA);
        }
        if tile_width <= 0 || tile_height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.g.bytes_left() < 3 * ncomponents {
            return Err(AVERROR_INVALIDDATA);
        }

        self.width = width;
        self.height = height;
        self.image_offset_x = image_offset_x;
        self.image_offset_y = image_offset_y;
        self.tile_width = tile_width;
        self.tile_height = tile_height;
        self.tile_offset_x = tile_offset_x;
        self.tile_offset_y = tile_offset_y;
        self.ncomponents = ncomponents;

        // cdef defaults when the JP2 container did not provide them
        if (0..ncomponents).any(|i| self.cdef[i] < 0) {
            for i in 0..ncomponents {
                self.cdef[i] = i as i32 + 1;
            }
            if ncomponents % 2 == 0 {
                self.cdef[ncomponents - 1] = 0;
            }
        }
        let mut cdef_used = 0i32;
        for i in 0..ncomponents {
            let c = self.cdef[i];
            if !(0..=3).contains(&c) {
                return Err(AVERROR_INVALIDDATA);
            }
            cdef_used |= 1 << c;
        }
        let expected = [0, 2, 3, 14, 15][ncomponents];
        if cdef_used != expected {
            return Err(AVERROR_INVALIDDATA);
        }

        for i in 0..ncomponents {
            let x = self.g.get_u8();
            self.cbps[i] = (x & 0x7f) + 1;
            self.precision = ffmax(i32::from(self.cbps[i]), self.precision);
            self.sgnd[i] = u8::from(x & 0x80 != 0);
            self.cdx[i] = i32::from(self.g.get_u8());
            self.cdy[i] = i32::from(self.g.get_u8());
            if self.cdx[i] == 0
                || self.cdx[i] == 3
                || self.cdx[i] > 4
                || self.cdy[i] == 0
                || self.cdy[i] == 3
                || self.cdy[i] > 4
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.num_xtiles = ceildiv(width - tile_offset_x, i64::from(tile_width)).max(0) as u32;
        self.num_ytiles = ceildiv(height - tile_offset_y, i64::from(tile_height)).max(0) as u32;
        if self.num_xtiles == 0 || self.num_ytiles == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let ntiles = u64::from(self.num_xtiles) * u64::from(self.num_ytiles);
        // There must be at least a SOT and SOD per tile (14 bytes).
        if ntiles * 14 > self.data.len() as u64 {
            self.num_xtiles = 0;
            self.num_ytiles = 0;
            return Err(-22); // AVERROR(EINVAL)
        }

        self.tile = vec![Tile::default(); ntiles as usize];
        for t in &mut self.tile {
            t.comp = (0..ncomponents).map(|_| Component::default()).collect();
        }

        let o_dimx = ceildivpow2(width - image_offset_x, 0);
        let o_dimy = ceildivpow2(height - image_offset_y, 0);
        let mut dimx = ceildiv(o_dimx, i64::from(self.cdx[0]));
        let mut dimy = ceildiv(o_dimy, i64::from(self.cdy[0]));
        for i in 1..ncomponents {
            dimx = ffmax(dimx, ceildiv(o_dimx, i64::from(self.cdx[i])));
            dimy = ffmax(dimy, ceildiv(o_dimy, i64::from(self.cdy[i])));
        }
        self.dimx = dimx;
        self.dimy = dimy;

        if self.pal8 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let cs = self.colour_space;
        let c0_ok = self.cdx[0] == 1 && self.cdy[0] == 1;
        let chroma_same = self.cdx[1] == self.cdx[2] && self.cdy[1] == self.cdy[2];
        if ncomponents == 1 && self.precision <= 8 {
            self.pix_fmt = AV_PIX_FMT_GRAY8;
        } else if ncomponents == 3 && self.precision <= 8 {
            if (cs == 16 || cs == 0) && c0_ok && chroma_same && self.cdx[1] == 1 && self.cdy[1] == 1
            {
                self.pix_fmt = AV_PIX_FMT_RGB24;
            } else if (cs == 18 || cs == 0) && c0_ok && chroma_same {
                self.pix_fmt = match (self.cdx[1], self.cdy[1]) {
                    (2, 2) => AV_PIX_FMT_YUV420P,
                    (2, 1) => AV_PIX_FMT_YUV422P,
                    (1, 2) => AV_PIX_FMT_YUV440P,
                    (1, 1) => AV_PIX_FMT_YUV444P,
                    _ => return Err(AVERROR_PATCHWELCOME),
                };
            } else {
                return Err(AVERROR_PATCHWELCOME);
            }
        } else {
            return Err(AVERROR_PATCHWELCOME);
        }
        Ok(())
    }

    /// `get_cap`: extended capabilities (HTJ2K signalling).
    fn get_cap(&mut self) -> Result<(), i32> {
        if self.g.bytes_left() < 6 {
            return Err(AVERROR_INVALIDDATA);
        }
        let pcap = self.g.get_be32();
        self.is_ht = (pcap >> (31 - (15 - 1))) & 1 != 0;
        let mut ccap_i = [0u16; 32];
        for i in 0..32 {
            if (pcap >> (31 - i)) & 1 != 0 {
                ccap_i[i] = self.g.get_be16();
            }
        }
        let ccap_15 = ccap_i[14];
        if self.is_ht {
            // Bits 14-15: HT set mode.
            self.ccap15_b14_15 = match (ccap_15 >> 14) & 0x3 {
                0x3 => 3, // HTJ2K_MIXED
                0x1 => 1, // HTJ2K_HTDECLARED
                0x0 => 0, // HTJ2K_HTONLY
                _ => return Err(-22), // AVERROR(EINVAL)
            };
            // Bit 13: MULTIHT is not supported.
            if (ccap_15 >> 13) & 1 != 0 {
                return Err(AVERROR_PATCHWELCOME);
            }
            self.ccap15_b12 = (ccap_15 >> 12) & 1 != 0;
            self.ccap15_b11 = (ccap_15 >> 11) & 1 != 0;
            self.ccap15_b05 = (ccap_15 >> 5) & 1 != 0;
            let p = ccap_15 & 0x1F;
            self.ht_b = if p == 0 {
                8
            } else if p < 20 {
                i32::from(p) + 8
            } else if p < 31 {
                4 * (i32::from(p) - 19) + 27
            } else {
                74
            };
            if self.ht_b > 31 {
                // Codestream exceeds available precision (B > 31).
                return Err(AVERROR_INVALIDDATA);
            }
        }
        Ok(())
    }

    fn get_rgn(&mut self) -> Result<(), i32> {
        let compno = if self.ncomponents < 257 {
            self.g.get_u8() as usize
        } else {
            self.g.get_be16() as usize
        };
        if self.g.get_u8() != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if compno < self.ncomponents {
            let v = self.g.get_u8();
            if v > 30 {
                return Err(AVERROR_PATCHWELCOME);
            }
            if self.curtileno == -1 {
                self.roi_shift[compno] = v;
            } else {
                let ti = self.curtileno as usize;
                if self.tile[ti].tp_idx != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.tile[ti].comp[compno].roi_shift = v;
            }
            Ok(())
        } else {
            Err(AVERROR_INVALIDDATA)
        }
    }

    fn get_sot(&mut self, n: i32) -> Result<(), i32> {
        if self.g.bytes_left() < 8 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.curtileno = 0;
        let isot = self.g.get_be16() as usize;
        if isot >= self.tile.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.curtileno = isot as i32;
        let psot = self.g.get_be32();
        let tpsot = self.g.get_u8();
        let _tnsot = self.g.get_u8();

        let left = self.g.bytes_left() as i64;
        let mut psot = i64::from(psot);
        if psot == 0 {
            psot = left - 2 + i64::from(n) + 2;
        }
        if psot > left - 2 + i64::from(n) + 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if tpsot as usize >= 32 {
            return Err(AVERROR_PATCHWELCOME);
        }

        let tp_end = self.g.tell() as i64 + psot - i64::from(n) - 2;
        if tp_end < self.g.tell() as i64 {
            return Err(AVERROR_INVALIDDATA);
        }

        let ti = isot;
        self.tile[ti].tp_idx = tpsot as usize;
        let tpi = tpsot as usize;
        self.tile[ti].tile_parts[tpi].tile_index = isot as u8;
        self.tile[ti].tile_parts[tpi].tp_end = tp_end as usize;

        if tpsot == 0 {
            self.tile[ti].codsty = self.codsty.clone();
            self.tile[ti].qntsty = self.qntsty.clone();
            self.tile[ti].poc = self.poc.clone();
            self.tile[ti].poc.is_default = true;
        }
        Ok(())
    }

    fn read_main_headers(&mut self) -> Result<(), i32> {
        let mut in_tile_headers = false;

        loop {
            if self.g.bytes_left() < 2 {
                break;
            }
            let marker = self.g.get_be16();
            let oldpos = self.g.tell();

            if (0xff30..=0xff3f).contains(&marker) {
                continue;
            }
            if marker == JPEG2000_SOD {
                if self.tile.is_empty() {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.curtileno < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let ti = self.curtileno as usize;
                let tpi = self.tile[ti].tp_idx;
                let tp_end = self.tile[ti].tile_parts[tpi].tp_end;
                if tp_end < self.g.tell() {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.tile[ti].tile_parts[tpi].tpg_start = self.g.tell();
                self.tile[ti].tile_parts[tpi].tpg_end = tp_end;
                self.g.seek(tp_end);
                continue;
            }
            if marker == JPEG2000_EOC {
                break;
            }

            let len = self.g.get_be16() as i32;
            if len < 2 || self.g.bytes_left() < (len - 2) as usize {
                // Missing EOC marker: upstream warns and stops.
                break;
            }

            let ret: Result<(), i32> = match marker {
                JPEG2000_SIZ => {
                    if self.ncomponents != 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.get_siz()
                }
                JPEG2000_CAP => {
                    if self.ncomponents == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.get_cap()
                }
                JPEG2000_COD => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ncomp = self.ncomponents;
                    if in_tile_headers {
                        let ti = self.curtileno as usize;
                        let mut props = self.tile[ti].properties;
                        let r = get_cod(&mut self.g, &mut self.tile[ti].codsty, ncomp, &mut props);
                        self.tile[ti].properties = props;
                        r
                    } else {
                        get_cod(&mut self.g, &mut self.codsty, ncomp, &mut self.properties)
                    }
                }
                JPEG2000_COC => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ncomp = self.ncomponents;
                    if in_tile_headers {
                        let ti = self.curtileno as usize;
                        let mut props = self.tile[ti].properties;
                        let r = get_coc(&mut self.g, &mut self.tile[ti].codsty, ncomp, &mut props);
                        self.tile[ti].properties = props;
                        r
                    } else {
                        get_coc(&mut self.g, &mut self.codsty, ncomp, &mut self.properties)
                    }
                }
                JPEG2000_QCD => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ncomp = self.ncomponents;
                    if in_tile_headers {
                        let ti = self.curtileno as usize;
                        let mut props = self.tile[ti].properties;
                        let r = get_qcd(&mut self.g, len, &mut self.tile[ti].qntsty, ncomp, &mut props);
                        self.tile[ti].properties = props;
                        r
                    } else {
                        get_qcd(&mut self.g, len, &mut self.qntsty, ncomp, &mut self.properties)
                    }
                }
                JPEG2000_QCC => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ncomp = self.ncomponents;
                    if in_tile_headers {
                        let ti = self.curtileno as usize;
                        let mut props = self.tile[ti].properties;
                        let r = get_qcc(&mut self.g, len, &mut self.tile[ti].qntsty, ncomp, &mut props);
                        self.tile[ti].properties = props;
                        r
                    } else {
                        get_qcc(&mut self.g, len, &mut self.qntsty, ncomp, &mut self.properties)
                    }
                }
                JPEG2000_POC => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let ncomp = self.ncomponents;
                    if in_tile_headers {
                        let ti = self.curtileno as usize;
                        let mut poc = self.tile[ti].poc.clone();
                        let r = get_poc(&mut self.g, len, &mut poc, ncomp);
                        self.tile[ti].poc = poc;
                        r
                    } else {
                        let mut poc = self.poc.clone();
                        let r = get_poc(&mut self.g, len, &mut poc, ncomp);
                        self.poc = poc;
                        r
                    }
                }
                JPEG2000_RGN => {
                    if in_tile_headers && self.is_ht && !self.ccap15_b11 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let r = self.get_rgn();
                    if self.is_ht && !self.ccap15_b12 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    r
                }
                JPEG2000_SOT => {
                    in_tile_headers = true;
                    self.get_sot(len)
                }
                JPEG2000_PLM | JPEG2000_COM => {
                    self.g.skip((len - 2) as usize);
                    Ok(())
                }
                JPEG2000_CRG => {
                    if self.ncomponents * 4 != (len - 2) as usize {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    self.g.skip((len - 2) as usize);
                    Ok(())
                }
                JPEG2000_TLM | JPEG2000_PLT | JPEG2000_CPF => {
                    self.g.skip((len - 2) as usize);
                    Ok(())
                }
                JPEG2000_PPM | JPEG2000_PPT => {
                    // Packed packet headers are not supported.
                    Err(AVERROR_PATCHWELCOME)
                }
                _ => {
                    self.g.skip((len - 2) as usize);
                    Ok(())
                }
            };

            if self.g.tell() as i64 - oldpos as i64 != i64::from(len) || ret.is_err() {
                return Err(ret.err().unwrap_or(-1));
            }
        }
        Ok(())
    }

    fn decode_frame(&mut self) -> Result<AVFrame, i32> {
        self.curtileno = -1;
        self.cdef = [-1; 4];

        if self.g.bytes_left() < 2 {
            return Err(AVERROR_INVALIDDATA);
        }

        // JP2 signature box
        if self.g.bytes_left() >= 12 {
            let a = self.g.get_be32();
            let b = self.g.get_be32();
            let c = self.g.get_be32();
            if a == 12 && b == 0x6A50_2020 && c == 0x0D0A_870A {
                if !self.jp2_find_codestream()? {
                    return Err(AVERROR_INVALIDDATA);
                }
            } else {
                self.g = ByteReader::new(self.data);
            }
        }

        while self.g.bytes_left() >= 3 && self.g.peek_be16() != JPEG2000_SOC {
            self.g.skip(1);
        }
        if self.g.get_be16() != JPEG2000_SOC {
            return Err(AVERROR_INVALIDDATA);
        }

        self.read_main_headers()?;
        if self.ncomponents == 0 || self.tile.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = self.make_frame();
        let ntiles = self.tile.len();
        for t in 0..ntiles {
            self.init_tile(t)?;
            self.decode_packets(t)?;
        }
        for t in 0..ntiles {
            self.decode_tile(t, &mut frame)?;
        }
        Ok(frame)
    }
}

fn init_component(
    comp: &mut Component,
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    cbps: i32,
    cdx: i32,
    cdy: i32,
) -> Result<(), i32> {
    if codsty.nreslevels2decode == 0 {
        return Err(AVERROR_INVALIDDATA);
    }
    let w = comp.coord[0][1] - comp.coord[0][0];
    let h = comp.coord[1][1] - comp.coord[1][0];
    if w <= 0 || h <= 0 || w > 32768 || h > 32768 {
        return Err(AVERROR_PATCHWELCOME);
    }

    comp.dwt.init(comp.coord, i32::from(codsty.nreslevels2decode) - 1, codsty.transform)?;

    let csize = w as usize * h as usize;
    if codsty.transform == FF_DWT97 {
        comp.f_data = vec![0f32; csize];
        comp.i_data.clear();
    } else {
        comp.i_data = vec![0i32; csize];
        comp.f_data.clear();
    }

    comp.reslevel = (0..codsty.nreslevels as usize)
        .map(|_| ResLevel::default())
        .collect();

    let coord_o = comp.coord_o;
    let mut gbandno = 0usize;
    for reslevelno in 0..codsty.nreslevels as usize {
        let declvl = codsty.nreslevels as i32 - reslevelno as i32;
        let prev_coord = if reslevelno > 0 {
            Some(comp.reslevel[reslevelno - 1].coord)
        } else {
            None
        };
        let rl = &mut comp.reslevel[reslevelno];
        for i in 0..2 {
            for j in 0..2 {
                rl.coord[i][j] = ceildivpow2(coord_o[i][j], declvl - 1);
            }
        }
        rl.log2_prec_width = codsty.log2_prec_widths[reslevelno];
        rl.log2_prec_height = codsty.log2_prec_heights[reslevelno];
        rl.nbands = if reslevelno == 0 { 1 } else { 3 };
        rl.num_precincts_x = if rl.coord[0][1] == rl.coord[0][0] {
            0
        } else {
            ceildivpow2(rl.coord[0][1], i32::from(rl.log2_prec_width))
                - (rl.coord[0][0] >> rl.log2_prec_width)
        };
        rl.num_precincts_y = if rl.coord[1][1] == rl.coord[1][0] {
            0
        } else {
            ceildivpow2(rl.coord[1][1], i32::from(rl.log2_prec_height))
                - (rl.coord[1][0] >> rl.log2_prec_height)
        };
        rl.band = (0..rl.nbands as usize).map(|_| Band::default()).collect();

        for bandno in 0..rl.nbands as usize {
            init_band(rl, codsty, qntsty, bandno, gbandno, reslevelno, cbps, coord_o, prev_coord)?;
            gbandno += 1;
        }
    }
    let _ = (cdx, cdy);
    Ok(())
}

fn exp2fi(x: i32) -> f32 {
    // 2^x for -126..=128 as the float bit pattern (x + 127) << 23.
    f32::from_bits(((x + 127) as u32).wrapping_shl(23))
}

fn band_stepsize(
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    bandno: usize,
    gbandno: usize,
    reslevelno: usize,
    cbps: i32,
) -> f32 {
    let mut fss: f32;
    match qntsty.quantsty {
        JPEG2000_QSTY_NONE => {
            fss = 1.0;
        }
        // QSTY_SI falls through to QSTY_SE in the C switch.
        JPEG2000_QSTY_SI | JPEG2000_QSTY_SE => {
            let gain = cbps;
            fss = exp2fi(gain - i32::from(qntsty.expn[gbandno]));
            fss *= f32::from(qntsty.mant[gbandno]) / 2048.0 + 1.0;
        }
        _ => return 0.0,
    }
    if codsty.transform != FF_DWT53 {
        let mut lband = 0;
        match bandno + usize::from(reslevelno > 0) {
            1 | 2 => {
                fss *= F_LFTG_X * 2.0;
                lband = 1;
            }
            3 => {
                fss *= F_LFTG_X * F_LFTG_X * 4.0;
            }
            _ => {}
        }
        let e = 2 * (i32::from(codsty.nreslevels2decode) - reslevelno as i32) + lband - 2;
        fss = (f64::from(fss) * (f64::from(F_LFTG_K)).powf(f64::from(e))) as f32;
    }
    if fss > (i32::MAX >> 15) as f32 {
        return 0.0;
    }
    fss
}

fn init_band(
    rl: &mut ResLevel,
    codsty: &CodingStyle,
    qntsty: &QuantStyle,
    bandno: usize,
    gbandno: usize,
    reslevelno: usize,
    cbps: i32,
    coord_o: [[i32; 2]; 2],
    prev_coord: Option<[[i32; 2]; 2]>,
) -> Result<(), i32> {
    let declvl = codsty.nreslevels as i32 - reslevelno as i32;
    let f_stepsize = band_stepsize(codsty, qntsty, bandno, gbandno, reslevelno, cbps);
    let i_stepsize = (f_stepsize * 32768.0).floor() as i32;

    let rl_coord = rl.coord;
    let rl_lpw = rl.log2_prec_width;
    let rl_lph = rl.log2_prec_height;
    let rl_npx = rl.num_precincts_x;

    let band = &mut rl.band[bandno];
    band.f_stepsize = f_stepsize;
    band.i_stepsize = i_stepsize;

    let log2_band_prec_width;
    let log2_band_prec_height;
    if reslevelno == 0 {
        for i in 0..2 {
            for j in 0..2 {
                band.coord[i][j] = ceildivpow2(coord_o[i][j], declvl - 1);
            }
        }
        log2_band_prec_width = i32::from(rl_lpw);
        log2_band_prec_height = i32::from(rl_lph);
        band.log2_cblk_width = ffmin(i32::from(codsty.log2_cblk_width), log2_band_prec_width);
        band.log2_cblk_height = ffmin(i32::from(codsty.log2_cblk_height), log2_band_prec_height);
    } else {
        for i in 0..2 {
            for j in 0..2 {
                let off = (((bandno + 1) >> i) & 1) as i32;
                band.coord[i][j] = ceildivpow2(coord_o[i][j] - (off << (declvl - 1)), declvl);
            }
        }
        if rl_lpw == 0 || rl_lph == 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        log2_band_prec_width = i32::from(rl_lpw) - 1;
        log2_band_prec_height = i32::from(rl_lph) - 1;
        band.log2_cblk_width = ffmin(i32::from(codsty.log2_cblk_width), log2_band_prec_width);
        band.log2_cblk_height = ffmin(i32::from(codsty.log2_cblk_height), log2_band_prec_height);
    }

    let nb_precincts = (rl_npx as i64 * i64::from(rl.num_precincts_y)) as i64;
    if nb_precincts < 0 || nb_precincts > i64::from(i32::MAX) {
        return Err(AVERROR_INVALIDDATA);
    }
    let band = &mut rl.band[bandno];
    band.prec = (0..nb_precincts as usize).map(|_| Prec::default()).collect();
    let band_coord = band.coord;
    let l2cw = band.log2_cblk_width;
    let l2ch = band.log2_cblk_height;
    if !(0..=16).contains(&l2cw) || !(0..=16).contains(&l2ch) {
        return Err(AVERROR_INVALIDDATA);
    }
    for precno in 0..nb_precincts as usize {
        init_prec(
            rl_coord,
            rl_lpw,
            rl_lph,
            rl_npx,
            band_coord,
            l2cw,
            l2ch,
            bandno,
            &mut band.prec[precno],
            precno,
            reslevelno,
            log2_band_prec_width,
            log2_band_prec_height,
            prev_coord,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn init_prec(
    rl_coord: [[i32; 2]; 2],
    rl_lpw: u8,
    rl_lph: u8,
    rl_npx: i32,
    band_coord: [[i32; 2]; 2],
    band_l2cw: i32,
    band_l2ch: i32,
    bandno: usize,
    prec: &mut Prec,
    precno: usize,
    reslevelno: usize,
    log2_band_prec_width: i32,
    log2_band_prec_height: i32,
    prev_coord: Option<[[i32; 2]; 2]>,
) -> Result<(), i32> {
    prec.decoded_layers = 0;

    prec.coord[0][0] = ((rl_coord[0][0] >> rl_lpw) + precno as i32 % rl_npx)
        * (1 << log2_band_prec_width);
    prec.coord[1][0] = ((rl_coord[1][0] >> rl_lph) + precno as i32 / rl_npx)
        * (1 << log2_band_prec_height);
    prec.coord[0][1] = prec.coord[0][0] + (1 << log2_band_prec_width);
    prec.coord[0][0] = ffmax(prec.coord[0][0], band_coord[0][0]);
    prec.coord[0][1] = ffmin(prec.coord[0][1], band_coord[0][1]);
    prec.coord[1][1] = prec.coord[1][0] + (1 << log2_band_prec_height);
    prec.coord[1][0] = ffmax(prec.coord[1][0], band_coord[1][0]);
    prec.coord[1][1] = ffmin(prec.coord[1][1], band_coord[1][1]);

    prec.nb_codeblocks_width =
        ceildivpow2(prec.coord[0][1], band_l2cw) - (prec.coord[0][0] >> band_l2cw);
    prec.nb_codeblocks_height =
        ceildivpow2(prec.coord[1][1], band_l2ch) - (prec.coord[1][0] >> band_l2ch);
    if prec.nb_codeblocks_width < 0 || prec.nb_codeblocks_height < 0 {
        return Err(AVERROR_INVALIDDATA);
    }

    prec.cblkincl = tag_tree_init(prec.nb_codeblocks_width, prec.nb_codeblocks_height);
    prec.zerobits = tag_tree_init(prec.nb_codeblocks_width, prec.nb_codeblocks_height);

    let nb_codeblocks = (prec.nb_codeblocks_width as i64) * i64::from(prec.nb_codeblocks_height);
    if nb_codeblocks > i64::from(i32::MAX) {
        return Err(-12); // ENOMEM
    }
    prec.cblk = (0..nb_codeblocks as usize).map(|_| Cblk::default()).collect();

    for cblkno in 0..nb_codeblocks as usize {
        let cblk = &mut prec.cblk[cblkno];

        let cx0 = (prec.coord[0][0] >> band_l2cw) << band_l2cw;
        let cx0 = cx0 + ((cblkno as i32 % prec.nb_codeblocks_width) << band_l2cw);
        cblk.coord[0][0] = ffmax(cx0, prec.coord[0][0]);

        let cy0 = (prec.coord[1][0] >> band_l2ch) << band_l2ch;
        let cy0 = cy0 + ((cblkno as i32 / prec.nb_codeblocks_width) << band_l2ch);
        cblk.coord[1][0] = ffmax(cy0, prec.coord[1][0]);

        cblk.coord[0][1] = ffmin(cx0 + (1 << band_l2cw), prec.coord[0][1]);
        cblk.coord[1][1] = ffmin(cy0 + (1 << band_l2ch), prec.coord[1][1]);

        let bpos = (bandno + usize::from(reslevelno > 0)) as i32;
        if bpos & 1 != 0 {
            let prev = prev_coord.ok_or(AVERROR_INVALIDDATA)?;
            cblk.coord[0][0] += prev[0][1] - prev[0][0];
            cblk.coord[0][1] += prev[0][1] - prev[0][0];
        }
        if bpos & 2 != 0 {
            let prev = prev_coord.ok_or(AVERROR_INVALIDDATA)?;
            cblk.coord[1][0] += prev[1][1] - prev[1][0];
            cblk.coord[1][1] += prev[1][1] - prev[1][0];
        }

        cblk.lblock = 3;
        cblk.length = 0;
        cblk.npasses = 0;
        cblk.zbp = 0;
        cblk.pass_lengths = [0; 2];
        cblk.ht_plhd = 0;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Packet decoding (tier-2)
// ---------------------------------------------------------------------------

fn getnpasses(g: &mut ByteReader, bit_index: &mut i32) -> i32 {
    if get_bits(g, bit_index, 1) == 0 {
        return 1;
    }
    if get_bits(g, bit_index, 1) == 0 {
        return 2;
    }
    let num = get_bits(g, bit_index, 2);
    if num != 3 {
        return 3 + num;
    }
    let num = get_bits(g, bit_index, 5);
    if num != 31 {
        return 6 + num;
    }
    let num = get_bits(g, bit_index, 7);
    37 + num
}

fn getlblockinc(g: &mut ByteReader, bit_index: &mut i32) -> i32 {
    let mut res = 0;
    while get_bits(g, bit_index, 1) != 0 {
        res += 1;
    }
    res
}

fn select_stream(
    g: &mut ByteReader,
    tile: &mut Tile,
    tp_index: &mut usize,
    codsty: &CodingStyle,
    bit_index: i32,
) {
    let mut idx = *tp_index;
    let data = g.data;
    let mut start = tile.tile_parts[idx].tpg_start;
    let mut end = tile.tile_parts[idx].tpg_end;
    *g = ByteReader::with_range(data, start, end);
    let mut is_end = g.bytes_left() == 0 && bit_index == 8;
    while is_end {
        if idx < 31 {
            idx += 1;
            start = tile.tile_parts[idx].tpg_start;
            end = tile.tile_parts[idx].tpg_end;
            *g = ByteReader::with_range(data, start, end);
            is_end = g.bytes_left() == 0 && bit_index == 8;
        } else {
            is_end = false;
        }
    }
    *tp_index = idx;
    if codsty.csty & CSTY_SOP != 0 {
        // SOP marker + Lsop(2) + Nsop(2)
        if g.peek_be32() == (u32::from(JPEG2000_SOP) << 16) | 0x0004 {
            g.skip(6);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn decode_packet(
    g: &mut ByteReader,
    bit_index: &mut i32,
    tile: &mut Tile,
    tp_index: &mut usize,
    compno: usize,
    reslevelno: usize,
    precno: usize,
    layno: usize,
    codsty: &CodingStyle,
    expn: &[u8; 4],
    numgbits: u8,
) -> Result<(), i32> {
    if layno < tile.comp[compno].reslevel[reslevelno].band[0].prec[precno].decoded_layers as usize
    {
        return Ok(());
    }
    tile.comp[compno].reslevel[reslevelno].band[0].prec[precno].decoded_layers = layno as i32 + 1;

    select_stream(g, tile, tp_index, codsty, *bit_index);

    let ret = get_bits(g, bit_index, 1);
    if ret == 0 {
        jpeg2000_flush(g, bit_index);
        if codsty.csty & CSTY_EPH != 0 && g.peek_be16() == JPEG2000_EPH {
            g.skip(2);
        }
        tile.tile_parts[*tp_index].tpg_start = g.tell();
        return Ok(());
    }

    let roi_shift = tile.comp[0].roi_shift;
    let nbands = tile.comp[compno].reslevel[reslevelno].nbands as usize;

    for bandno in 0..nbands {
        let band_empty = {
            let band = &tile.comp[compno].reslevel[reslevelno].band[bandno];
            band.coord[0][0] == band.coord[0][1] || band.coord[1][0] == band.coord[1][1]
        };
        if band_empty {
            continue;
        }
        let nb_code_blocks = {
            let p = &tile.comp[compno].reslevel[reslevelno].band[bandno].prec[precno];
            p.nb_codeblocks_height * p.nb_codeblocks_width
        };
        for cblkno in 0..nb_code_blocks.max(0) as usize {
            let prec =
                &mut tile.comp[compno].reslevel[reslevelno].band[bandno].prec[precno];
            let cblk = &mut prec.cblk[cblkno];
            let incl: bool;
            if !cblk.incl {
                cblk.modes = codsty.cblk_style;
                if cblk.modes >= 0x40 {
                    // HT code-block: may start with placeholder passes.
                    cblk.ht_plhd = 1;
                }
                if layno > 0 {
                    // The C code computes this value and then discards it; the
                    // tag-tree bit consumption still has to happen.
                    let _ = tag_tree_decode(g, bit_index, &mut prec.cblkincl, cblkno, 1)?;
                }
                incl = tag_tree_decode(g, bit_index, &mut prec.cblkincl, cblkno, layno as i32 + 1)?
                    == layno as i32;
                if incl {
                    let zbp = tag_tree_decode(g, bit_index, &mut prec.zerobits, cblkno, 100)?;
                    let v = i32::from(expn[bandno]) + i32::from(numgbits)
                        - 1
                        - (zbp - i32::from(roi_shift));
                    if !(0..=30).contains(&v) {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    cblk.incl = true;
                    cblk.nonzerobits = v as u8;
                    cblk.zbp = zbp;
                    cblk.lblock = 3;
                }
            } else {
                incl = get_bits(g, bit_index, 1) != 0;
            }

            if !incl {
                continue;
            }

            let mut newpasses = getnpasses(g, bit_index);
            if newpasses <= 0 {
                return Err(newpasses);
            }
            if i32::from(cblk.npasses) + newpasses >= JPEG2000_MAX_PASSES {
                return Err(AVERROR_PATCHWELCOME);
            }
            let llen = getlblockinc(g, bit_index);
            if llen < 0 {
                return Err(llen);
            }
            if i32::from(cblk.lblock) + llen + av_log2(newpasses) > 16 {
                return Err(AVERROR_PATCHWELCOME);
            }
            cblk.nb_lengthinc = 0;
            cblk.nb_terminationsinc = 0;
            cblk.lengthinc = vec![0u16; newpasses as usize];
            let new_len = (cblk.nb_terminations + newpasses + 1).max(0) as usize;
            cblk.data_start.resize(new_len, 0);
            cblk.lblock = cblk.lblock.wrapping_add(llen as u8);

            // Count the number of necessary terminations (non-HT only).
            if cblk.modes & 0x40 == 0 {
                let mut newpasses_copy = newpasses;
                let mut npasses_copy = i32::from(cblk.npasses);
                while newpasses_copy > 0 {
                    let mut newpasses1 = 0;
                    while newpasses1 < newpasses_copy {
                        newpasses1 += 1;
                        if needs_termination(codsty.cblk_style, npasses_copy + newpasses1 - 1) != 0
                        {
                            cblk.nb_terminationsinc += 1;
                            break;
                        }
                    }
                    npasses_copy += newpasses1;
                    newpasses_copy -= newpasses1;
                }
            }

            let mut bits_to_read: i32 = 0;
            let mut segment_bytes: u32 = 0;
            let mut segment_passes: i32 = 0;
            let mut next_segment_passes: i32 = 0;
            let mut bypass_term_threshold: i32 = 0;
            let mut pass_bound: i32;
            let mut href_passes: i32;

            let ht_mixed = cblk.modes & 0xc0 == 0xc0;

            if cblk.ht_plhd != 0 {
                href_passes = (i32::from(cblk.npasses) + newpasses - 1) % 3;
                segment_passes = newpasses - href_passes;
                pass_bound = 2;
                bits_to_read = i32::from(cblk.lblock);
                if segment_passes < 1 {
                    // No possible HT cleanup pass here; may have placeholder
                    // passes or an original J2K block bitstream (MIXED mode).
                    segment_passes = newpasses;
                    while pass_bound <= segment_passes {
                        bits_to_read += 1;
                        pass_bound += pass_bound;
                    }
                    segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
                    if segment_bytes != 0 && ht_mixed {
                        cblk.ht_plhd = 0;
                        cblk.modes &= !0x40;
                    }
                } else {
                    while pass_bound <= segment_passes {
                        bits_to_read += 1;
                        pass_bound += pass_bound;
                    }
                    segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
                    if segment_bytes != 0 {
                        // No more placeholder passes.
                        if !ht_mixed {
                            // Must be the first HT cleanup pass.
                            next_segment_passes = 2;
                            cblk.ht_plhd = 0;
                            cblk.pass_lengths[0] = segment_bytes;
                        } else if cblk.lblock > 3
                            && segment_bytes > 1
                            && (segment_bytes >> (bits_to_read - 1)) == 0
                        {
                            // Must be the first HT cleanup pass (length MSB is 0).
                            next_segment_passes = 2;
                            cblk.ht_plhd = 0;
                            cblk.pass_lengths[0] = segment_bytes;
                        } else {
                            // Must have an original (non-HT) block coding pass.
                            cblk.modes &= !0x40;
                            cblk.ht_plhd = 0;
                            segment_passes = newpasses;
                            while pass_bound <= segment_passes {
                                bits_to_read += 1;
                                pass_bound += pass_bound;
                                segment_bytes <<= 1;
                                segment_bytes += get_bits(g, bit_index, 1) as u32;
                            }
                        }
                    } else {
                        // Probably parsing placeholder passes; read an extra
                        // length bit to verify.
                        segment_passes = newpasses;
                        if pass_bound <= segment_passes {
                            loop {
                                bits_to_read += 1;
                                pass_bound += pass_bound;
                                segment_bytes <<= 1;
                                segment_bytes += get_bits(g, bit_index, 1) as u32;
                                if pass_bound > segment_passes {
                                    break;
                                }
                            }
                            if segment_bytes != 0 && ht_mixed {
                                cblk.modes &= !0x40;
                                cblk.ht_plhd = 0;
                            }
                        }
                    }
                }
            } else if cblk.modes & 0x40 != 0 {
                // Quality layer commences with a non-initial HT coding pass.
                segment_passes = i32::from(cblk.npasses) % 3;
                if segment_passes == 0 {
                    // newpasses is a HT cleanup pass; next segment has
                    // refinement passes.
                    segment_passes = 1;
                    next_segment_passes = 2;
                } else {
                    // newpasses = 1 means npasses is HT SigProp; 2 means
                    // newpasses is HT MagRef pass.
                    segment_passes = if newpasses > 1 { 3 - segment_passes } else { 1 };
                    next_segment_passes = 1;
                    bits_to_read = av_log2(segment_passes);
                }
                bits_to_read += i32::from(cblk.lblock);
                segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
                // Length information for the HT refinement segment.
                cblk.pass_lengths[1] = cblk.pass_lengths[1].wrapping_add(segment_bytes);
            } else if cblk.modes & (CBLK_TERMALL | CBLK_BYPASS) == 0 {
                // Common case: a single segment per packet.
                bits_to_read = i32::from(cblk.lblock) + av_log2(i32::from(newpasses as u8));
                segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
                segment_passes = newpasses;
            } else if cblk.modes & CBLK_TERMALL != 0 {
                // Restart mode.
                bits_to_read = i32::from(cblk.lblock);
                segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
                segment_passes = 1;
                next_segment_passes = 1;
            } else {
                // Selective arithmetic coding bypass.
                bypass_term_threshold = 10;
                if i32::from(cblk.npasses) < bypass_term_threshold {
                    segment_passes = bypass_term_threshold - i32::from(cblk.npasses);
                    if segment_passes > newpasses {
                        segment_passes = newpasses;
                    }
                    while (2i32 << bits_to_read) <= segment_passes {
                        bits_to_read += 1;
                    }
                    next_segment_passes = 2;
                } else if (i32::from(cblk.npasses) - bypass_term_threshold) % 3 < 2 {
                    segment_passes = if newpasses > 1 {
                        2 - (i32::from(cblk.npasses) - bypass_term_threshold) % 3
                    } else {
                        1
                    };
                    bits_to_read = av_log2(segment_passes);
                    next_segment_passes = 1;
                } else {
                    segment_passes = 1;
                    next_segment_passes = 2;
                }
                bits_to_read += i32::from(cblk.lblock);
                segment_bytes = get_bits(g, bit_index, bits_to_read) as u32;
            }

            cblk.npasses = cblk.npasses.wrapping_add(segment_passes as u8);
            if cblk.nb_lengthinc < cblk.lengthinc.len() {
                cblk.lengthinc[cblk.nb_lengthinc] = segment_bytes as u16;
            }
            cblk.nb_lengthinc += 1;

            if cblk.modes & 0x40 != 0 && cblk.ht_plhd == 0 {
                newpasses -= segment_passes;
                while newpasses > 0 {
                    let segment_passes2 = if newpasses > 1 { next_segment_passes } else { 1 };
                    next_segment_passes = 3 - next_segment_passes;
                    bits_to_read = i32::from(cblk.lblock) + av_log2(segment_passes2);
                    let segment_bytes2 = get_bits(g, bit_index, bits_to_read) as u32;
                    newpasses -= segment_passes2;
                    // Fast refinement pass.
                    cblk.pass_lengths[1] = cblk.pass_lengths[1].wrapping_add(segment_bytes2);
                    cblk.npasses = cblk.npasses.wrapping_add(segment_passes2 as u8);
                    if cblk.nb_lengthinc < cblk.lengthinc.len() {
                        cblk.lengthinc[cblk.nb_lengthinc] = segment_bytes2 as u16;
                    }
                    cblk.nb_lengthinc += 1;
                }
            } else {
                newpasses -= segment_passes;
                while newpasses > 0 {
                    if bypass_term_threshold != 0 {
                        let segment_passes2 =
                            if newpasses > 1 { next_segment_passes } else { 1 };
                        next_segment_passes = 3 - next_segment_passes;
                        bits_to_read = i32::from(cblk.lblock) + av_log2(segment_passes2);
                        let segment_bytes2 = get_bits(g, bit_index, bits_to_read) as u32;
                        newpasses -= segment_passes2;
                        cblk.npasses = cblk.npasses.wrapping_add(segment_passes2 as u8);
                        if cblk.nb_lengthinc < cblk.lengthinc.len() {
                            cblk.lengthinc[cblk.nb_lengthinc] = segment_bytes2 as u16;
                        }
                        cblk.nb_lengthinc += 1;
                    } else {
                        // Corrupted packet header (C logs a warning and continues).
                        bits_to_read = i32::from(cblk.lblock);
                        let segment_bytes2 = get_bits(g, bit_index, bits_to_read) as u32;
                        newpasses -= 1;
                        cblk.npasses = cblk.npasses.wrapping_add(1);
                        if cblk.nb_lengthinc < cblk.lengthinc.len() {
                            cblk.lengthinc[cblk.nb_lengthinc] = segment_bytes2 as u16;
                        }
                        cblk.nb_lengthinc += 1;
                    }
                }
            }

            let mut tmp_length = 0u16;
            for i in 0..cblk.nb_lengthinc.min(cblk.lengthinc.len()) {
                tmp_length = tmp_length.max(cblk.lengthinc[i]);
            }
            cblk.data.reserve(tmp_length as usize);
        }
    }

    jpeg2000_flush(g, bit_index);
    if codsty.csty & CSTY_EPH != 0 && g.peek_be16() == JPEG2000_EPH {
        g.skip(2);
    }
    tile.tile_parts[*tp_index].tpg_start = g.tell();

    // Copy the code-block data segments out of the packet stream.
    for bandno in 0..nbands {
        let nb_code_blocks = {
            let p = &tile.comp[compno].reslevel[reslevelno].band[bandno].prec[precno];
            p.nb_codeblocks_height * p.nb_codeblocks_width
        };
        for cblkno in 0..nb_code_blocks.max(0) as usize {
            let cblk =
                &mut tile.comp[compno].reslevel[reslevelno].band[bandno].prec[precno].cblk[cblkno];
            if cblk.nb_terminationsinc == 0 && cblk.lengthinc.is_empty() {
                continue;
            }
            for cwsno in 0..cblk.lengthinc.len() {
                let inc = cblk.lengthinc[cwsno] as usize;
                if g.bytes_left() < inc {
                    return Err(AVERROR_INVALIDDATA);
                }
                let bytes = g.get_bytes(inc);
                cblk.data.extend_from_slice(bytes);
                cblk.length += inc;
                cblk.lengthinc[cwsno] = 0;
                if cblk.nb_terminationsinc > 0 {
                    cblk.nb_terminationsinc -= 1;
                    cblk.nb_terminations += 1;
                    cblk.data.push(0xff);
                    cblk.data.push(0xff);
                    cblk.length += 2;
                    let nt = cblk.nb_terminations as usize;
                    if cblk.data_start.len() <= nt {
                        cblk.data_start.resize(nt + 1, 0);
                    }
                    cblk.data_start[nt] = cblk.length as i32;
                }
            }
            cblk.lengthinc.clear();
            cblk.nb_lengthinc = 0;
        }
    }
    tile.tile_parts[*tp_index].tpg_start = g.tell();
    Ok(())
}

// ---------------------------------------------------------------------------
// Tier-2 / tile handling
// ---------------------------------------------------------------------------

impl Jp2Context<'_> {
    fn init_tile(&mut self, tileno: usize) -> Result<(), i32> {
        let tilex = tileno % self.num_xtiles as usize;
        let tiley = tileno / self.num_xtiles as usize;

        let c00 = av_clip(
            tilex as i64 * i64::from(self.tile_width) + i64::from(self.tile_offset_x),
            i64::from(self.image_offset_x),
            i64::from(self.width),
        );
        let c01 = av_clip(
            (tilex as i64 + 1) * i64::from(self.tile_width) + i64::from(self.tile_offset_x),
            i64::from(self.image_offset_x),
            i64::from(self.width),
        );
        let c10 = av_clip(
            tiley as i64 * i64::from(self.tile_height) + i64::from(self.tile_offset_y),
            i64::from(self.image_offset_y),
            i64::from(self.height),
        );
        let c11 = av_clip(
            (tiley as i64 + 1) * i64::from(self.tile_height) + i64::from(self.tile_offset_y),
            i64::from(self.image_offset_y),
            i64::from(self.height),
        );
        self.tile[tileno].coord = [[c00, c01], [c10, c11]];

        for compno in 0..self.ncomponents {
            let cdx = self.cdx[compno].max(1);
            let cdy = self.cdy[compno].max(1);
            let cbps = i32::from(self.cbps[compno]);
            let roi_main = self.roi_shift[compno];
            let codsty = self.tile[tileno].codsty[compno].clone();
            let qntsty = self.tile[tileno].qntsty[compno].clone();
            let comp = &mut self.tile[tileno].comp[compno];
            comp.coord_o[0][0] = ceildiv(c00, i64::from(cdx));
            comp.coord_o[0][1] = ceildiv(c01, i64::from(cdx));
            comp.coord_o[1][0] = ceildiv(c10, i64::from(cdy));
            comp.coord_o[1][1] = ceildiv(c11, i64::from(cdy));
            // reduction_factor == 0
            comp.coord[0][0] = comp.coord_o[0][0];
            comp.coord[0][1] = comp.coord_o[0][1];
            comp.coord[1][0] = comp.coord_o[1][0];
            comp.coord[1][1] = comp.coord_o[1][1];
            if comp.roi_shift == 0 {
                comp.roi_shift = roi_main;
            }
            if !codsty.init {
                return Err(AVERROR_INVALIDDATA);
            }
            if self.is_ht && !self.ccap15_b05 && codsty.transform == 0 {
                // Lossy DWT in an HTREV HT set.
                return Err(AVERROR_INVALIDDATA);
            }
            if self.is_ht
                && u8::from(self.ccap15_b14_15) != (codsty.cblk_style >> 6)
                && self.ccap15_b14_15 != 0
            {
                // SPcod/SPcoc does not match bits 14-15 of Ccap15.
                return Err(AVERROR_INVALIDDATA);
            }
            init_component(comp, &codsty, &qntsty, cbps, cdx, cdy)?;
        }
        Ok(())
    }

    fn decode_one_packet(
        &mut self,
        tile_idx: usize,
        compno: usize,
        reslevelno: usize,
        precno: usize,
        layno: usize,
        tp_index: &mut usize,
    ) -> Result<(), i32> {
        let (codsty, expn, numgbits) = {
            let tile = &self.tile[tile_idx];
            let codsty = tile.codsty[compno].clone();
            let q = &tile.qntsty[compno];
            let base = if reslevelno > 0 {
                3 * (reslevelno - 1) + 1
            } else {
                0
            };
            let mut expn = [0u8; 4];
            for (k, e) in expn.iter_mut().enumerate() {
                *e = q.expn.get(base + k).copied().unwrap_or(0);
            }
            (codsty, expn, q.nguardbits)
        };
        let g = &mut self.g;
        let bit_index = &mut self.bit_index;
        let tile = &mut self.tile[tile_idx];
        decode_packet(
            g,
            bit_index,
            tile,
            tp_index,
            compno,
            reslevelno,
            precno,
            layno,
            &codsty,
            &expn,
            numgbits,
        )
    }

    fn decode_packets(&mut self, tile_idx: usize) -> Result<(), i32> {
        self.bit_index = 8;
        let mut tp_index = 0usize;
        let nb_poc = self.tile[tile_idx].poc.nb_poc;
        if nb_poc > 0 {
            for i in 0..nb_poc {
                let e = self.tile[tile_idx].poc.poc[i];
                let lye = i32::from(e.lye_poc).min(i32::from(self.tile[tile_idx].codsty[0].nlayers));
                let cep = i32::from(e.cepoc).min(self.ncomponents as i32);
                self.decode_packets_po_iteration(
                    tile_idx,
                    i32::from(e.rspoc),
                    i32::from(e.cspoc),
                    lye,
                    i32::from(e.repoc),
                    cep,
                    i32::from(e.ppoc),
                    &mut tp_index,
                )?;
            }
        } else {
            let nlayers = i32::from(self.tile[tile_idx].codsty[0].nlayers);
            let prog = i32::from(self.tile[tile_idx].codsty[0].prog_order);
            let ncomp = self.ncomponents as i32;
            self.decode_packets_po_iteration(tile_idx, 0, 0, nlayers, 33, ncomp, prog, &mut tp_index)?;
        }
        // EOC marker reached
        self.g.skip(2);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_packets_po_iteration(
        &mut self,
        tile_idx: usize,
        rspoc: i32,
        cspoc: i32,
        lyepoc: i32,
        repoc: i32,
        cepoc: i32,
        ppoc: i32,
        tp_index: &mut usize,
    ) -> Result<(), i32> {
        match ppoc {
            PGOD_RLCP => {
                let mut ok_reslevel = true;
                let mut reslevelno = rspoc;
                while ok_reslevel && reslevelno < repoc {
                    ok_reslevel = false;
                    for layno in 0..lyepoc {
                        for compno in cspoc..cepoc {
                            let nres = i32::from(
                                self.tile[tile_idx].codsty[compno as usize].nreslevels,
                            );
                            if reslevelno < nres {
                                ok_reslevel = true;
                                let npx = self.tile[tile_idx].comp[compno as usize].reslevel
                                    [reslevelno as usize]
                                    .num_precincts_x;
                                let npy = self.tile[tile_idx].comp[compno as usize].reslevel
                                    [reslevelno as usize]
                                    .num_precincts_y;
                                for precno in 0..(npx as i64 * npy as i64).max(0) as usize {
                                    self.decode_one_packet(
                                        tile_idx,
                                        compno as usize,
                                        reslevelno as usize,
                                        precno,
                                        layno as usize,
                                        tp_index,
                                    )?;
                                }
                            }
                        }
                    }
                    reslevelno += 1;
                }
            }

            PGOD_LRCP => {
                for layno in 0..lyepoc {
                    let mut ok_reslevel = true;
                    let mut reslevelno = rspoc;
                    while ok_reslevel && reslevelno < repoc {
                        ok_reslevel = false;
                        for compno in cspoc..cepoc {
                            let nres = i32::from(
                                self.tile[tile_idx].codsty[compno as usize].nreslevels,
                            );
                            if reslevelno < nres {
                                ok_reslevel = true;
                                let npx = self.tile[tile_idx].comp[compno as usize].reslevel
                                    [reslevelno as usize]
                                    .num_precincts_x;
                                let npy = self.tile[tile_idx].comp[compno as usize].reslevel
                                    [reslevelno as usize]
                                    .num_precincts_y;
                                for precno in 0..(npx as i64 * npy as i64).max(0) as usize {
                                    self.decode_one_packet(
                                        tile_idx,
                                        compno as usize,
                                        reslevelno as usize,
                                        precno,
                                        layno as usize,
                                        tp_index,
                                    )?;
                                }
                            }
                        }
                        reslevelno += 1;
                    }
                }
            }

            PGOD_CPRL => {
                for compno in cspoc..cepoc {
                    let compno = compno as usize;
                    let nres = i32::from(self.tile[tile_idx].codsty[compno].nreslevels);
                    let mut step_x = 32i32;
                    let mut step_y = 32i32;
                    if rspoc >= ffmin(nres, repoc) {
                        continue;
                    }
                    for reslevelno in rspoc..ffmin(nres, repoc) {
                        let reducedresno = nres - 1 - reslevelno;
                        let rlevel = &self.tile[tile_idx].comp[compno].reslevel
                            [reslevelno as usize];
                        step_x = ffmin(step_x, i32::from(rlevel.log2_prec_width) + reducedresno);
                        step_y = ffmin(step_y, i32::from(rlevel.log2_prec_height) + reducedresno);
                    }
                    if step_x >= 31 || step_y >= 31 {
                        return Err(AVERROR_PATCHWELCOME);
                    }
                    let step_x = 1i32 << step_x;
                    let step_y = 1i32 << step_y;
                    let tx0 = self.tile[tile_idx].coord[0][0];
                    let tx1 = self.tile[tile_idx].coord[0][1];
                    let ty0 = self.tile[tile_idx].coord[1][0];
                    let ty1 = self.tile[tile_idx].coord[1][1];
                    let cdx = self.cdx[compno];
                    let cdy = self.cdy[compno];
                    let mut y = ty0;
                    while y < ty1 {
                        let mut x = tx0;
                        while x < tx1 {
                            for reslevelno in rspoc..ffmin(nres, repoc) {
                                let reducedresno = nres - 1 - reslevelno;
                                let rlevel = &self.tile[tile_idx].comp[compno].reslevel
                                    [reslevelno as usize];
                                let lpw = i32::from(rlevel.log2_prec_width);
                                let lph = i32::from(rlevel.log2_prec_height);
                                let xc = x / cdx;
                                let yc = y / cdy;
                                let sh_y = lph + reducedresno;
                                let sh_x = lpw + reducedresno;
                                if sh_y < 63 && (yc as i64) % (1i64 << sh_y) != 0 && y != ty0 {
                                    continue;
                                }
                                if sh_x < 63 && (xc as i64) % (1i64 << sh_x) != 0 && x != tx0 {
                                    continue;
                                }
                                let prcx = (ceildivpow2(xc, reducedresno) >> lpw) as u32;
                                let prcy = (ceildivpow2(yc, reducedresno) >> lph) as u32;
                                let prcx = prcx.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[0][0], reducedresno)
                                        >> lpw) as u32,
                                );
                                let prcy = prcy.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[1][0], reducedresno)
                                        >> lph) as u32,
                                );
                                let num_px = rlevel.num_precincts_x as u32;
                                let num_py = rlevel.num_precincts_y as u32;
                                let precno = prcx.wrapping_add(num_px.wrapping_mul(prcy));
                                if prcx >= num_px || prcy >= num_py {
                                    continue;
                                }
                                for layno in 0..lyepoc {
                                    self.decode_one_packet(
                                        tile_idx,
                                        compno,
                                        reslevelno as usize,
                                        precno as usize,
                                        layno as usize,
                                        tp_index,
                                    )?;
                                }
                            }
                            x = (x / step_x + 1) * step_x;
                        }
                        y = (y / step_y + 1) * step_y;
                    }
                }
            }

            PGOD_RPCL => {
                let mut ok_reslevel = true;
                let mut reslevelno = rspoc;
                while ok_reslevel && reslevelno < repoc {
                    ok_reslevel = false;
                    let mut step_x = 30i32;
                    let mut step_y = 30i32;
                    for compno in cspoc..cepoc {
                        let compno = compno as usize;
                        let nres = i32::from(self.tile[tile_idx].codsty[compno].nreslevels);
                        if reslevelno < nres {
                            let reducedresno = nres - 1 - reslevelno;
                            let rlevel =
                                &self.tile[tile_idx].comp[compno].reslevel[reslevelno as usize];
                            step_x = ffmin(
                                step_x,
                                i32::from(rlevel.log2_prec_width) + reducedresno,
                            );
                            step_y = ffmin(
                                step_y,
                                i32::from(rlevel.log2_prec_height) + reducedresno,
                            );
                        }
                    }
                    let step_x = 1i32 << step_x;
                    let step_y = 1i32 << step_y;
                    let tx0 = self.tile[tile_idx].coord[0][0];
                    let tx1 = self.tile[tile_idx].coord[0][1];
                    let ty0 = self.tile[tile_idx].coord[1][0];
                    let ty1 = self.tile[tile_idx].coord[1][1];
                    let mut y = ty0;
                    while y < ty1 {
                        let mut x = tx0;
                        while x < tx1 {
                            for compno in cspoc..cepoc {
                                let compno = compno as usize;
                                let nres = i32::from(self.tile[tile_idx].codsty[compno].nreslevels);
                                let reducedresno = nres - 1 - reslevelno;
                                if reslevelno >= nres {
                                    continue;
                                }
                                let cdx = self.cdx[compno];
                                let cdy = self.cdy[compno];
                                if cdx == 0 || cdy == 0 {
                                    return Err(AVERROR_INVALIDDATA);
                                }
                                let rlevel =
                                    &self.tile[tile_idx].comp[compno].reslevel[reslevelno as usize];
                                let lpw = i32::from(rlevel.log2_prec_width);
                                let lph = i32::from(rlevel.log2_prec_height);
                                let trx0 = ceildiv(tx0, i64::from(cdx) << reducedresno);
                                let try0 = ceildiv(ty0, i64::from(cdy) << reducedresno);
                                let sh_y = lph + reducedresno;
                                let sh_x = lpw + reducedresno;
                                if !(sh_y >= 63 || y as i64 % (i64::from(cdy) << sh_y) == 0
                                    || (y == ty0
                                        && ((i64::from(try0) << reducedresno)
                                            % (1i64 << sh_y))
                                            != 0))
                                {
                                    continue;
                                }
                                if !(sh_x >= 63 || x as i64 % (i64::from(cdx) << sh_x) == 0
                                    || (x == tx0
                                        && ((i64::from(trx0) << reducedresno)
                                            % (1i64 << sh_x))
                                            != 0))
                                {
                                    continue;
                                }
                                let prcx = (ceildiv(x, i64::from(cdx) << reducedresno) >> lpw) as u32;
                                let prcy = (ceildiv(y, i64::from(cdy) << reducedresno) >> lph) as u32;
                                let prcx = prcx.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[0][0], reducedresno)
                                        >> lpw) as u32,
                                );
                                let prcy = prcy.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[1][0], reducedresno)
                                        >> lph) as u32,
                                );
                                let num_px = rlevel.num_precincts_x as u32;
                                let num_py = rlevel.num_precincts_y as u32;
                                let precno = prcx.wrapping_add(num_px.wrapping_mul(prcy));
                                ok_reslevel = true;
                                if prcx >= num_px || prcy >= num_py {
                                    continue;
                                }
                                for layno in 0..lyepoc {
                                    self.decode_one_packet(
                                        tile_idx,
                                        compno,
                                        reslevelno as usize,
                                        precno as usize,
                                        layno as usize,
                                        tp_index,
                                    )?;
                                }
                            }
                            x = (x / step_x + 1) * step_x;
                        }
                        y = (y / step_y + 1) * step_y;
                    }
                    reslevelno += 1;
                }
            }

            PGOD_PCRL => {
                let mut step_x = 32i32;
                let mut step_y = 32i32;
                for compno in cspoc..cepoc {
                    let compno = compno as usize;
                    let nres = i32::from(self.tile[tile_idx].codsty[compno].nreslevels);
                    for reslevelno in rspoc..ffmin(nres, repoc) {
                        let reducedresno = nres - 1 - reslevelno;
                        let rlevel =
                            &self.tile[tile_idx].comp[compno].reslevel[reslevelno as usize];
                        step_x = ffmin(step_x, i32::from(rlevel.log2_prec_width) + reducedresno);
                        step_y = ffmin(step_y, i32::from(rlevel.log2_prec_height) + reducedresno);
                    }
                }
                if step_x >= 31 || step_y >= 31 {
                    return Err(AVERROR_PATCHWELCOME);
                }
                let step_x = 1i32 << step_x;
                let step_y = 1i32 << step_y;
                let tx0 = self.tile[tile_idx].coord[0][0];
                let tx1 = self.tile[tile_idx].coord[0][1];
                let ty0 = self.tile[tile_idx].coord[1][0];
                let ty1 = self.tile[tile_idx].coord[1][1];
                let mut y = ty0;
                while y < ty1 {
                    let mut x = tx0;
                    while x < tx1 {
                        for compno in cspoc..cepoc {
                            let compno = compno as usize;
                            let nres = i32::from(self.tile[tile_idx].codsty[compno].nreslevels);
                            let cdx = self.cdx[compno];
                            let cdy = self.cdy[compno];
                            if cdx == 0 || cdy == 0 {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            for reslevelno in rspoc..ffmin(nres, repoc) {
                                let reducedresno = nres - 1 - reslevelno;
                                let rlevel =
                                    &self.tile[tile_idx].comp[compno].reslevel[reslevelno as usize];
                                let lpw = i32::from(rlevel.log2_prec_width);
                                let lph = i32::from(rlevel.log2_prec_height);
                                let trx0 = ceildiv(tx0, i64::from(cdx) << reducedresno);
                                let try0 = ceildiv(ty0, i64::from(cdy) << reducedresno);
                                let sh_y = lph + reducedresno;
                                let sh_x = lpw + reducedresno;
                                if !(sh_y >= 63 || y as i64 % (i64::from(cdy) << sh_y) == 0
                                    || (y == ty0
                                        && ((i64::from(try0) << reducedresno)
                                            % (1i64 << sh_y))
                                            != 0))
                                {
                                    continue;
                                }
                                if !(sh_x >= 63 || x as i64 % (i64::from(cdx) << sh_x) == 0
                                    || (x == tx0
                                        && ((i64::from(trx0) << reducedresno)
                                            % (1i64 << sh_x))
                                            != 0))
                                {
                                    continue;
                                }
                                let prcx = (ceildiv(x, i64::from(cdx) << reducedresno) >> lpw) as u32;
                                let prcy = (ceildiv(y, i64::from(cdy) << reducedresno) >> lph) as u32;
                                let prcx = prcx.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[0][0], reducedresno)
                                        >> lpw) as u32,
                                );
                                let prcy = prcy.wrapping_sub(
                                    (ceildivpow2(self.tile[tile_idx].comp[compno].coord_o[1][0], reducedresno)
                                        >> lph) as u32,
                                );
                                let num_px = rlevel.num_precincts_x as u32;
                                let num_py = rlevel.num_precincts_y as u32;
                                let precno = prcx.wrapping_add(num_px.wrapping_mul(prcy));
                                if prcx >= num_px || prcy >= num_py {
                                    continue;
                                }
                                for layno in 0..lyepoc {
                                    self.decode_one_packet(
                                        tile_idx,
                                        compno,
                                        reslevelno as usize,
                                        precno as usize,
                                        layno as usize,
                                        tp_index,
                                    )?;
                                }
                            }
                        }
                        x = (x / step_x + 1) * step_x;
                    }
                    y = (y / step_y + 1) * step_y;
                }
            }

            _ => {}
        }
        Ok(())
    }

    fn decode_tile(&mut self, tileno: usize, frame: &mut AVFrame) -> Result<(), i32> {
        for compno in 0..self.ncomponents {
            let codsty = self.tile[tileno].codsty[compno].clone();
            let qntsty = self.tile[tileno].qntsty[compno].clone();
            tile_codeblocks(&mut self.tile[tileno].comp[compno], &codsty, &qntsty)?;
        }
        if self.tile[tileno].codsty[0].mct != 0 {
            mct_decode(&mut self.tile[tileno]);
        }
        write_tile_frame(
            &self.tile[tileno],
            frame,
            self.precision,
            &self.cbps,
            &self.cdx,
            &self.cdy,
            self.image_offset_x,
            self.image_offset_y,
            &self.cdef,
            self.ncomponents,
            self.pix_fmt,
        )
    }

    fn make_frame(&self) -> AVFrame {
        let mut frame = AVFrame::new();
        frame.width = self.dimx;
        frame.height = self.dimy;
        frame.format = self.pix_fmt;
        if is_planar(self.pix_fmt) {
            for compno in 0..self.ncomponents {
                let plane = if self.cdef[compno] != 0 {
                    (self.cdef[compno] - 1) as usize
                } else {
                    self.ncomponents - 1
                };
                let pw = ceildiv(self.dimx, i64::from(self.cdx[compno].max(1))).max(1) as usize;
                let ph = ceildiv(self.dimy, i64::from(self.cdy[compno].max(1))).max(1) as usize;
                frame.buf[plane] = Some(AVBuffer::new(pw * ph));
                frame.linesize[plane] = pw as i32;
            }
        } else {
            let bpp = if self.pix_fmt == AV_PIX_FMT_RGB24 { 3 } else { 1 };
            let linesize = self.dimx.max(1) as usize * bpp;
            frame.buf[0] = Some(AVBuffer::new(linesize * self.dimy.max(1) as usize));
            frame.linesize[0] = linesize as i32;
        }
        frame
    }
}

fn is_planar(pix_fmt: i32) -> bool {
    matches!(
        pix_fmt,
        AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUV422P | AV_PIX_FMT_YUV440P | AV_PIX_FMT_YUV444P
    )
}

// ---------------------------------------------------------------------------
// Tier-1 integration: code-block loop, dequantization, DWT, MCT
// ---------------------------------------------------------------------------

fn dequantization_int(
    x: i32,
    y: i32,
    comp_w: usize,
    idata: &mut [i32],
    t1: &T1Context,
    i_stepsize: i32,
    m_b: i32,
    cblk: &Cblk,
) {
    let w = (cblk.coord[0][1] - cblk.coord[0][0]) as usize;
    let h = (cblk.coord[1][1] - cblk.coord[1][0]) as usize;
    let downshift = ffmin(31 - m_b, 31);
    let stride = t1.stride as usize;
    for j in 0..h {
        let base = comp_w * (y as usize + j) + x as usize;
        for i in 0..w {
            let mut val = t1.data[j * stride + i] as i32;
            if val < 0 {
                val = -((val & i32::MAX) >> downshift);
            } else {
                val >>= downshift;
            }
            if let Some(dst) = idata.get_mut(base + i) {
                if i_stepsize == 32768 {
                    *dst = val;
                } else {
                    *dst = ((i64::from(val) * i64::from(i_stepsize)) / 65536) as i32;
                }
            }
        }
    }
}

fn dequantization_float(
    x: i32,
    y: i32,
    comp_w: usize,
    fdata: &mut [f32],
    t1: &T1Context,
    f_stepsize: f32,
    m_b: i32,
    cblk: &Cblk,
) {
    let w = (cblk.coord[0][1] - cblk.coord[0][0]) as usize;
    let h = (cblk.coord[1][1] - cblk.coord[1][0]) as usize;
    let downshift = 31 - m_b;
    let fscale = f_stepsize / ((1i64 << downshift) as f32);
    let stride = t1.stride as usize;
    for j in 0..h {
        let base = comp_w * (y as usize + j) + x as usize;
        for i in 0..w {
            let mut val = t1.data[j * stride + i] as i32;
            if val < 0 {
                val = -(val & i32::MAX);
            }
            if let Some(dst) = fdata.get_mut(base + i) {
                *dst = val as f32 * fscale;
            }
        }
    }
}

fn dequantization_int_97(
    x: i32,
    y: i32,
    comp_w: usize,
    idata: &mut [i32],
    t1: &T1Context,
    f_stepsize: f32,
    m_b: i32,
    cblk: &Cblk,
) -> i32 {
    let w = (cblk.coord[0][1] - cblk.coord[0][0]) as usize;
    let h = (cblk.coord[1][1] - cblk.coord[1][0]) as usize;
    let downshift = 31 - m_b;
    const PRESCALE: i32 = 6;
    let mut fscale = f_stepsize / ((1i64 << downshift) as f32);
    fscale *= (1 << PRESCALE) as f32;
    fscale *= (1 << (16 + I_PRESHIFT)) as f32;
    let scale = (fscale + 0.5) as i32;
    let stride = t1.stride as usize;
    for j in 0..h {
        let base = comp_w * (y as usize + j) + x as usize;
        for i in 0..w {
            let mut val = t1.data[j * stride + i] as i32;
            if val < 0 {
                val = -(val & i32::MAX);
            }
            val = ((i64::from(val) + (1i64 << (PRESCALE - 1))) >> PRESCALE) as i32;
            if let Some(dst) = idata.get_mut(base + i) {
                *dst = rshift_i64(i64::from(val) * i64::from(scale), 16) as i32;
            }
        }
    }
    scale
}

fn tile_codeblocks(
    comp: &mut Component,
    codsty: &CodingStyle,
    quantsty: &QuantStyle,
) -> Result<(), i32> {
    let comp_w = (comp.coord[0][1] - comp.coord[0][0]) as usize;
    let stride = (1i32 << codsty.log2_cblk_width) + 2;
    let mut coded = false;
    let mut subbandno = 0usize;

    for reslevelno in 0..codsty.nreslevels2decode as usize {
        let nbands = comp.reslevel[reslevelno].nbands as usize;
        for bandno in 0..nbands {
            let bandpos = bandno + usize::from(reslevelno > 0);
            let m_b = i32::from(quantsty.expn[subbandno]) + i32::from(quantsty.nguardbits) - 1;
            let (bw, bh) = {
                let band = &comp.reslevel[reslevelno].band[bandno];
                (
                    band.coord[0][1] - band.coord[0][0],
                    band.coord[1][1] - band.coord[1][0],
                )
            };
            if bw == 0 || bh == 0 {
                subbandno += 1;
                continue;
            }
            if m_b > 31 {
                return Err(AVERROR_PATCHWELCOME);
            }
            let nprec = (comp.reslevel[reslevelno].num_precincts_x as i64
                * i64::from(comp.reslevel[reslevelno].num_precincts_y))
                .max(0) as usize;
            for precno in 0..nprec {
                let nb = (comp.reslevel[reslevelno].band[bandno].prec[precno]
                    .nb_codeblocks_width as i64
                    * i64::from(
                        comp.reslevel[reslevelno].band[bandno].prec[precno]
                            .nb_codeblocks_height,
                    ))
                .max(0) as usize;
                for cblkno in 0..nb {
                    let (w, h) = {
                        let c = &comp.reslevel[reslevelno].band[bandno].prec[precno].cblk[cblkno];
                        (
                            c.coord[0][1] - c.coord[0][0],
                            c.coord[1][1] - c.coord[1][0],
                        )
                    };
                    if w <= 0 || h <= 0 {
                        continue;
                    }
                    let mut t1 = T1Context::new(stride, h);
                    let ret = {
                        let cblk =
                            &mut comp.reslevel[reslevelno].band[bandno].prec[precno].cblk[cblkno];
                        decode_cblk(
                            codsty,
                            &mut t1,
                            cblk,
                            w,
                            h,
                            bandpos,
                            comp.roi_shift,
                            m_b,
                        )?
                    };
                    if ret == 0 {
                        continue;
                    }
                    coded = true;
                    let (x, y) = {
                        let c = &comp.reslevel[reslevelno].band[bandno].prec[precno].cblk[cblkno];
                        (
                            c.coord[0][0] - comp.reslevel[reslevelno].band[bandno].coord[0][0],
                            c.coord[1][0] - comp.reslevel[reslevelno].band[bandno].coord[1][0],
                        )
                    };
                    let i_stepsize = comp.reslevel[reslevelno].band[bandno].i_stepsize;
                    let f_stepsize = comp.reslevel[reslevelno].band[bandno].f_stepsize;
                    let cblk_ref =
                        &comp.reslevel[reslevelno].band[bandno].prec[precno].cblk[cblkno];
                    match codsty.transform {
                        FF_DWT97 => dequantization_float(
                            x,
                            y,
                            comp_w,
                            &mut comp.f_data,
                            &t1,
                            f_stepsize,
                            m_b,
                            cblk_ref,
                        ),
                        FF_DWT97_INT => {
                            let scale = dequantization_int_97(
                                x,
                                y,
                                comp_w,
                                &mut comp.i_data,
                                &t1,
                                f_stepsize,
                                m_b,
                                cblk_ref,
                            );
                            comp.reslevel[reslevelno].band[bandno].i_stepsize = scale;
                        }
                        _ => dequantization_int(
                            x,
                            y,
                            comp_w,
                            &mut comp.i_data,
                            &t1,
                            i_stepsize,
                            m_b,
                            cblk_ref,
                        ),
                    }
                }
            }
            subbandno += 1;
        }
    }

    if coded {
        match codsty.transform {
            FF_DWT97 => comp.dwt.decode_float(&mut comp.f_data),
            _ => comp.dwt.decode_int(&mut comp.i_data),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Inverse MCT (jpeg2000dsp.c)
// ---------------------------------------------------------------------------

fn rct_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    for i in 0..csize {
        let s0 = src0[i] as u32;
        let s1 = src1[i] as u32;
        let s2 = src2[i] as u32;
        let i1 = s0.wrapping_sub((((s2.wrapping_add(s1)) as i32) >> 2) as u32);
        let i0 = i1.wrapping_add(s2) as i32;
        let i2 = i1.wrapping_add(s1) as i32;
        src0[i] = i0;
        src1[i] = i1 as i32;
        src2[i] = i2;
    }
}

fn ict_int(src0: &mut [i32], src1: &mut [i32], src2: &mut [i32], csize: usize) {
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        let t0 = (26345u32
            .wrapping_mul(s2 as u32)
            .wrapping_add(1 << 15) as i32)
            >> 16;
        let i0 = s0.wrapping_add(s2).wrapping_add(t0);
        let t1 = (22553u32
            .wrapping_mul(s1 as u32)
            .wrapping_add(1 << 15) as i32)
            >> 16;
        let t2 = (46802u32
            .wrapping_mul(s2 as u32)
            .wrapping_add(1 << 15) as i32)
            >> 16;
        let i1 = s0.wrapping_sub(t1).wrapping_sub(t2);
        let t3 = ((-14942i32) as u32)
            .wrapping_mul(s1 as u32)
            .wrapping_add(1 << 15) as i32
            >> 16;
        let i2 = s0.wrapping_add(2i32.wrapping_mul(s1)).wrapping_add(t3);
        src0[i] = i0;
        src1[i] = i1;
        src2[i] = i2;
    }
}

fn ict_float(src0: &mut [f32], src1: &mut [f32], src2: &mut [f32], csize: usize) {
    for i in 0..csize {
        let s0 = src0[i];
        let s1 = src1[i];
        let s2 = src2[i];
        let i0f = s0 + 1.402f32 * s2;
        let i1f = s0 - 0.34413f32 * s1 - 0.71414f32 * s2;
        let i2f = s0 + 1.772f32 * s1;
        src0[i] = i0f;
        src1[i] = i1f;
        src2[i] = i2f;
    }
}

fn mct_decode(tile: &mut Tile) {
    for i in 1..3 {
        if tile.codsty[0].transform != tile.codsty[i].transform {
            return;
        }
        if tile.comp[0].coord != tile.comp[i].coord {
            return;
        }
    }
    let transform = tile.codsty[0].transform;
    let csize = ((tile.comp[0].coord[0][1] - tile.comp[0].coord[0][0]) as i64
        * i64::from(tile.comp[0].coord[1][1] - tile.comp[0].coord[1][0]))
    .max(0) as usize;

    let (c0, rest) = tile.comp.split_at_mut(1);
    let (c1, c2) = rest.split_at_mut(1);
    let a = &mut c0[0];
    let b = &mut c1[0];
    let d = &mut c2[0];
    match transform {
        FF_DWT53 => rct_int(&mut a.i_data, &mut b.i_data, &mut d.i_data, csize),
        FF_DWT97 => ict_float(&mut a.f_data, &mut b.f_data, &mut d.f_data, csize),
        _ => ict_int(&mut a.i_data, &mut b.i_data, &mut d.i_data, csize),
    }
}

// ---------------------------------------------------------------------------
// Frame output (WRITE_FRAME)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn write_tile_frame(
    tile: &Tile,
    frame: &mut AVFrame,
    precision: i32,
    cbps: &[u8; 4],
    cdx: &[i32; 4],
    cdy: &[i32; 4],
    image_offset_x: i32,
    image_offset_y: i32,
    cdef: &[i32; 4],
    ncomponents: usize,
    pix_fmt: i32,
) -> Result<(), i32> {
    let planar = is_planar(pix_fmt);

    for compno in 0..ncomponents {
        let codsty = &tile.codsty[compno];
        let comp = &tile.comp[compno];
        let cbps_c = i32::from(cbps[compno]);
        let cdx_c = cdx[compno].max(1);
        let cdy_c = cdy[compno].max(1);

        let plane = if planar {
            if cdef[compno] != 0 {
                (cdef[compno] - 1) as usize
            } else {
                ncomponents - 1
            }
        } else {
            0
        };
        let pixelsize = if planar {
            1
        } else if pix_fmt == AV_PIX_FMT_RGB24 {
            3
        } else {
            1
        };
        let dstoffset = if planar {
            0
        } else if cdef[compno] != 0 {
            (cdef[compno] - 1) as usize
        } else {
            compno
        };

        let w = comp.coord[0][1] - ceildiv(image_offset_x, i64::from(cdx_c));
        let h = comp.coord[1][1] - ceildiv(image_offset_y, i64::from(cdy_c));
        let y_start = comp.coord[1][0] - ceildiv(image_offset_y, i64::from(cdy_c));
        let x_start = comp.coord[0][0] - ceildiv(image_offset_x, i64::from(cdx_c));

        let linesize = frame.linesize[plane].max(0) as usize;
        if linesize == 0 {
            continue;
        }
        let dst = frame.plane_mut(plane);
        let mut src_idx = 0usize;

        let mut y = y_start;
        while y < h {
            let row = (y as usize).saturating_mul(linesize);
            let mut x = x_start;
            while x < w {
                let raw = if codsty.transform == FF_DWT97 {
                    // lrintf(): nearest integer (ties to even in C); the lossy
                    // path is compared with a tolerance.
                    comp.f_data.get(src_idx).copied().unwrap_or(0.0).round() as i32
                } else {
                    comp.i_data.get(src_idx).copied().unwrap_or(0)
                };
                let mut val = raw + (1 << (cbps_c - 1));
                val = av_clip(
                    i64::from(val),
                    0,
                    (1i64 << cbps_c) - 1,
                );
                let out = (val << (precision - cbps_c)) as u8;
                let idx = row + (x as usize) * pixelsize + dstoffset;
                if idx < dst.len() {
                    dst[idx] = out;
                }
                src_idx += 1;
                x += 1;
            }
            y += 1;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Public decoder
// ---------------------------------------------------------------------------

/// JPEG 2000 (Part 1) decoder.
#[derive(Debug)]
pub struct Jpeg2000Decoder {
    par: Option<AVCodecParameters>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    done: bool,
}

impl Jpeg2000Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            par: None,
            queue: VecDeque::new(),
            flushed: false,
            done: false,
        }
    }

    fn decode_all(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        decode_jpeg2000(data)
    }
}

/// One-shot decode helper (tests/CLI): decodes a single JPEG 2000 codestream
/// (raw `.j2k`/`.j2c` or a `.jp2` container) into the first frame.
pub fn decode_jpeg2000(data: &[u8]) -> Result<AVFrame, i32> {
    let mut ctx = Jp2Context::new(data);
    ctx.decode_frame()
}

impl Default for Jpeg2000Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder for Jpeg2000Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.par = Some(par.clone());
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                if self.done {
                    return Ok(());
                }
                let frame = self.decode_all(pkt.data())?;
                self.queue.push_back(frame);
                self.done = true;
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None => {
                if self.flushed || self.done {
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
        self.done = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_JPEG2000
    }

    fn name(&self) -> &'static str {
        "jpeg2000"
    }
}




#[cfg(test)]
mod j2k_dwt_tests {
    use super::*;

    fn sd_1d53(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
        if i1 <= i0 + 1 {
            if i0 == 1 {
                buf[(o + 1) as usize] *= 2;
            }
            return;
        }
        extend53(buf, o, i0, i1);
        let mut i = ((i0 + 1) >> 1) - 1;
        while i < (i1 + 1) >> 1 {
            let idx = (o + 2 * i) as usize;
            let sum = buf[idx].wrapping_add(buf[idx + 2]);
            buf[idx + 1] = buf[idx + 1].wrapping_sub(sum >> 1);
            i += 1;
        }
        let mut i = (i0 + 1) >> 1;
        while i < (i1 + 1) >> 1 {
            let idx = (o + 2 * i) as usize;
            let sum = buf[idx - 1].wrapping_add(buf[idx + 1]).wrapping_add(2);
            buf[idx] = buf[idx].wrapping_add(sum >> 2);
            i += 1;
        }
    }

    fn encode53(ctx: &DwtContext, t: &mut [i32]) {
        let w = ctx.linelen[ctx.ndeclevels as usize - 1][0] as usize;
        let mut line = vec![0i32; ctx.i_linebuf.len()];
        for lev in (0..ctx.ndeclevels as usize).rev() {
            let lh = ctx.linelen[lev][0];
            let lv = ctx.linelen[lev][1];
            let mh = i32::from(ctx.mods[lev][0]);
            let mv = i32::from(ctx.mods[lev][1]);
            // VER_SD
            let lb = 3 + mv;
            for lp in 0..lh {
                let mut i = 0;
                while i < lv {
                    line[(lb + i) as usize] = t[w * i as usize + lp as usize];
                    i += 1;
                }
                sd_1d53(&mut line, 3, mv, mv + lv);
                let mut j = 0;
                let mut i = mv;
                while i < lv {
                    t[w * j as usize + lp as usize] = line[(lb + i) as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mv;
                while i < lv {
                    t[w * j as usize + lp as usize] = line[(lb + i) as usize];
                    i += 2;
                    j += 1;
                }
            }
            // HOR_SD
            let lb = 3 + mh;
            for lp in 0..lv {
                let mut i = 0;
                while i < lh {
                    line[(lb + i) as usize] = t[w * lp as usize + i as usize];
                    i += 1;
                }
                sd_1d53(&mut line, 3, mh, mh + lh);
                let mut j = 0;
                let mut i = mh;
                while i < lh {
                    t[w * lp as usize + j as usize] = line[(lb + i) as usize];
                    i += 2;
                    j += 1;
                }
                let mut i = 1 - mh;
                while i < lh {
                    t[w * lp as usize + j as usize] = line[(lb + i) as usize];
                    i += 2;
                    j += 1;
                }
            }
        }
    }

    fn lcg(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*state >> 16) as i32 & 0xff) - 128
    }

    #[test]
    fn dwt53_roundtrip() {
        for &(wd, ht, lev) in &[(4i32, 4i32, 2i32), (5, 5, 2), (7, 9, 2), (8, 8, 3), (13, 17, 3), (64, 64, 5), (63, 65, 4)] {
            let mut ctx = DwtContext::new();
            ctx.init([[0, wd], [0, ht]], lev, FF_DWT53).unwrap();
            let n = (wd * ht) as usize;
            let mut state = 12345u32;
            let orig: Vec<i32> = (0..n).map(|_| lcg(&mut state)).collect();
            let mut data = orig.clone();
            encode53(&ctx, &mut data);
            ctx.decode53(&mut data);
            assert_eq!(data, orig, "size {}x{} lev {}", wd, ht, lev);
        }
    }
}

#[cfg(test)]
mod j2k_dwt_1d_tests {
    use super::*;

    fn sd_1d53(buf: &mut [i32], o: i32, i0: i32, i1: i32) {
        if i1 <= i0 + 1 {
            if i0 == 1 { buf[(o + 1) as usize] *= 2; }
            return;
        }
        extend53(buf, o, i0, i1);
        let mut i = ((i0 + 1) >> 1) - 1;
        while i < (i1 + 1) >> 1 {
            let idx = (o + 2 * i) as usize;
            let sum = buf[idx].wrapping_add(buf[idx + 2]);
            buf[idx + 1] = buf[idx + 1].wrapping_sub(sum >> 1);
            i += 1;
        }
        let mut i = (i0 + 1) >> 1;
        while i < (i1 + 1) >> 1 {
            let idx = (o + 2 * i) as usize;
            let sum = buf[idx - 1].wrapping_add(buf[idx + 1]).wrapping_add(2);
            buf[idx] = buf[idx].wrapping_add(sum >> 2);
            i += 1;
        }
    }

    #[test]
    fn dwt53_1d_roundtrip() {
        for n in 1..=12i32 {
            for i0 in 0..=1 {
                let o = 6;
                let mut line = vec![0i32; 40];
                let mut st = 7u32;
                let orig: Vec<i32> = (0..n).map(|_| { st = st.wrapping_mul(1103515245).wrapping_add(12345); ((st >> 16) as i32 & 0xff) - 128 }).collect();
                for i in 0..n { line[(o + i0 + i) as usize] = orig[i as usize]; }
                sd_1d53(&mut line, o, i0, i0 + n);
                sr_1d53(&mut line, o, i0, i0 + n);
                let got: Vec<i32> = (0..n).map(|i| line[(o + i0 + i) as usize]).collect();
                assert_eq!(got, orig, "n {} i0 {}", n, i0);
            }
        }
    }
}
