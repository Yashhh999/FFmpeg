//! Microsoft Screen 2 (Windows Media Video 9 Screen) decoder.
//!
//! Literal port of `libavcodec/mss2.c` and `libavcodec/mss2dsp.c`, together
//! with the MSS12 slice-decoding core from `libavcodec/mss12.c` that
//! `mss2.c` drives (models, pixel contexts, region/mask/motion decoding).
//!
//! # Documented limits
//!
//! WMV9-coded rectangles (`has_wmv9` pictures whose rectangles are marked
//! `coded`) are decoded by upstream through the full VC-1 I-frame decoder
//! (`ff_vc1_decode_blocks`) plus the loop filter. This crate's registered
//! `vc1` module exposes no entry point for a bare VC-1 frame with an
//! externally configured context, and its I-frame loop filter is not
//! implemented, so such rectangles are rejected with
//! [`AVERROR_PATCHWELCOME`] instead of producing wrong pixels. Everything
//! else (arithmetic-coded MSS12 pictures, RLE pictures, RGB555 pictures,
//! palettes, slice splitting, inter pictures with copy/motion modes and the
//! WMV9 blit/upsample DSP) is ported.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSS2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_RGB24, AV_PIX_FMT_RGB555LE};
use rustmpeg_util::{
    AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME,
};
use std::collections::VecDeque;

// ---------------------------------------------------------------------------
// Shared constants (mss12.h)
// ---------------------------------------------------------------------------

const MODEL_MAX_SYMS: usize = 256;

const THRESH_ADAPTIVE: i32 = -1;
const THRESH_LOW: i32 = 15;
const THRESH_HIGH: i32 = 50;
const MAX_OVERREAD: i32 = 16;

const SEC_ORDER_SIZES: [usize; 4] = [1, 7, 6, 1];

const MAX_WMV9_RECTANGLES: usize = 20;
const ARITH2_PADDING: usize = 2;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

/// `av_log2` (libavutil/intmath.h): floor(log2(v)) for v > 0, 0 for v == 0,
/// 31 for negative values (they convert to a large unsigned).
#[inline]
fn av_log2(v: i32) -> i32 {
    let u = v as u32;
    if u == 0 {
        0
    } else {
        31 - u.leading_zeros() as i32
    }
}

/// `av_ceil_log2`: ceil(log2(x)), 0 for x <= 1.
#[inline]
fn av_ceil_log2(x: i32) -> i32 {
    if x <= 1 {
        0
    } else {
        32 - ((x - 1) as u32).leading_zeros() as i32
    }
}

/// `av_clip` (libavutil/common.h).
#[inline]
fn av_clip(a: i32, amin: i32, amax: i32) -> i32 {
    if a < amin {
        amin
    } else if a > amax {
        amax
    } else {
        a
    }
}

/// `av_clip_uint8`.
#[inline]
fn av_clip_uint8(a: i32) -> u8 {
    if !(0..=255).contains(&a) {
        if a < 0 {
            0
        } else {
            255
        }
    } else {
        a as u8
    }
}

/// Left shift with C/x86 semantics for out-of-range counts (keeps the
/// decoder panic-free on malformed input; in-range counts are exact).
#[inline]
fn shl32(x: i32, s: i32) -> i32 {
    ((x as u32) << ((s as u32) & 31)) as i32
}

/// Arithmetic right shift with C/x86 semantics for out-of-range counts.
#[inline]
fn shr32(x: i32, s: i32) -> i32 {
    if s < 0 {
        shl32(x, -s)
    } else {
        x >> (s & 31)
    }
}

#[inline]
fn get_u8(buf: &[u8], off: isize) -> u8 {
    if off < 0 {
        return 0;
    }
    buf.get(off as usize).copied().unwrap_or(0)
}

#[inline]
fn set_u8(buf: &mut [u8], off: isize, v: u8) {
    if off >= 0 {
        if let Some(p) = buf.get_mut(off as usize) {
            *p = v;
        }
    }
}

#[inline]
fn get_u16(buf: &[u8], off: isize) -> u16 {
    if off < 0 {
        return 0;
    }
    let o = off as usize;
    match (buf.get(o), buf.get(o + 1)) {
        (Some(a), Some(b)) => u16::from_le_bytes([*a, *b]),
        _ => 0,
    }
}

#[inline]
fn set_u16(buf: &mut [u8], off: isize, v: u16) {
    if off >= 0 {
        let o = off as usize;
        let b = v.to_le_bytes();
        if o + 1 < buf.len() {
            buf[o] = b[0];
            buf[o + 1] = b[1];
        }
    }
}

/// `AV_WB24` at a byte offset.
#[inline]
fn set_wb24(buf: &mut [u8], off: isize, v: u32) {
    if off >= 0 {
        let o = off as usize;
        if o + 2 < buf.len() {
            buf[o] = (v >> 16) as u8;
            buf[o + 1] = (v >> 8) as u8;
            buf[o + 2] = v as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// ByteContext (libavcodec/bytestream.h, checked reads)
// ---------------------------------------------------------------------------

/// `GetByteContext` with bytestream2's clamping semantics: a checked read
/// past `end` returns 0 without advancing. `end` may extend past the real
/// buffer by a padding allowance; those bytes read as zero, exactly like
/// FFmpeg's zeroed `AV_INPUT_BUFFER_PADDING_SIZE` tail.
struct ByteContext<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> ByteContext<'a> {
    fn new(data: &'a [u8], padding: usize) -> Self {
        Self {
            data,
            pos: 0,
            end: data.len().saturating_add(padding),
        }
    }

    fn get_byte(&mut self) -> i32 {
        if self.pos >= self.end {
            return 0;
        }
        let b = self.data.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b as i32
    }

    /// `bytestream2_get_be24`: checked 3-byte read.
    fn get_be24(&mut self) -> i32 {
        if self.end - self.pos < 3 {
            return 0;
        }
        let a = self.get_byte();
        let b = self.get_byte();
        let c = self.get_byte();
        (a << 16) | (b << 8) | c
    }

    fn tell(&self) -> usize {
        self.pos
    }
}

// ---------------------------------------------------------------------------
// Arithmetic coder (mss2.c: arith2)
// ---------------------------------------------------------------------------

struct Arith2 {
    low: i32,
    high: i32,
    value: i32,
    overread: i32,
}

impl Arith2 {
    fn init(gb: &mut ByteContext) -> Self {
        Self {
            low: 0,
            high: 0xFF_FFFF,
            value: gb.get_be24(),
            overread: 0,
        }
    }

    fn normalise(&mut self, gb: &mut ByteContext) {
        while (self.high >> 15) - (self.low >> 15) < 2 {
            if (self.low ^ self.high) & 0x10000 != 0 {
                self.high ^= 0x8000;
                self.value ^= 0x8000;
                self.low ^= 0x8000;
            }
            self.high = ((self.high as u16 as i32) << 8) | 0xFF;
            self.value = ((self.value as u16 as i32) << 8) | gb.get_byte();
            self.low = (self.low as u16 as i32) << 8;
        }
    }

    /// `ARITH_GET_BIT(arith2)`.
    fn get_bit(&mut self, gb: &mut ByteContext) -> i32 {
        let range = self.high - self.low + 1;
        let bit = (2 * self.value - self.low >= self.high) as i32;
        if bit != 0 {
            self.low += range >> 1;
        } else {
            self.high = self.low + (range >> 1) - 1;
        }
        self.normalise(gb);
        bit
    }

    /// L. Stuiver and A. Moffat: "Piecewise Integer Mapping for
    /// Arithmetic Coding" (DCC '98).
    fn get_scaled_value(value: i32, n: i32, range: i32) -> i32 {
        let split = n.wrapping_mul(2).wrapping_sub(range);
        if value > split {
            split.wrapping_add((value - split) >> 1)
        } else {
            value
        }
    }

    fn rescale_interval(&mut self, range: i32, low: i32, high: i32, n: i32) {
        let _ = range;
        let split = n.wrapping_mul(2).wrapping_sub(range);
        if high > split {
            self.high = split.wrapping_add((high - split) << 1);
        } else {
            self.high = high;
        }
        self.high = self.high.wrapping_add(self.low - 1);
        if low > split {
            self.low = self.low.wrapping_add(split.wrapping_add((low - split) << 1));
        } else {
            self.low = self.low.wrapping_add(low);
        }
    }

    fn get_number(&mut self, gb: &mut ByteContext, n: i32) -> i32 {
        let range = self.high - self.low + 1;
        let mut scale = av_log2(range) - av_log2(n);
        let mut nn = n;
        if shl32(nn, scale) > range {
            scale -= 1;
        }
        nn = shl32(nn, scale);
        let val = shr32(Self::get_scaled_value(self.value.wrapping_sub(self.low), nn, range), scale);
        self.rescale_interval(range, shl32(val, scale), shl32(val + 1, scale), nn);
        self.normalise(gb);
        val
    }

    fn get_prob(&mut self, probs: &[i16; MODEL_MAX_SYMS + 1]) -> i32 {
        let range = self.high - self.low + 1;
        let mut n = probs[0] as i32;
        let mut scale = av_log2(range) - av_log2(n);
        if shl32(n, scale) > range {
            scale -= 1;
        }
        n = shl32(n, scale);
        let val = shr32(Self::get_scaled_value(self.value.wrapping_sub(self.low), n, range), scale);
        let mut i = 0usize;
        // while (probs[++i] > val);
        loop {
            i += 1;
            if i >= probs.len() {
                i = probs.len() - 1;
                break;
            }
            if probs[i] as i32 <= val {
                break;
            }
        }
        self.rescale_interval(
            range,
            shl32(probs[i] as i32, scale),
            shl32(probs[i - 1] as i32, scale),
            n,
        );
        i as i32
    }

    /// `ARITH_GET_MODEL_SYM(arith2)`.
    fn get_model_sym(&mut self, gb: &mut ByteContext, m: &mut Model) -> i32 {
        let idx = self.get_prob(&m.cum_prob);
        let val = m.idx2sym[idx as usize] as i32;
        m.update(idx);
        self.normalise(gb);
        val
    }

    fn get_consumed_bytes(&self, gb: &ByteContext) -> i32 {
        let diff = (self.high >> 16) - (self.low >> 16);
        let bp = ((gb.tell() as i32) - 3) << 3;
        let mut bits = 1i32;
        let mut d = diff;
        // C loops forever when diff == 0; bound it to stay panic/hang-free.
        while d & 0x80 == 0 {
            bits += 1;
            d <<= 1;
            if bits > 33 {
                break;
            }
        }
        ((bits + bp + 7) >> 3) + (((self.low >> 16) + 1 == self.high >> 16) as i32)
    }
}

// ---------------------------------------------------------------------------
// MSS12 models (mss12.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Model {
    cum_prob: [i16; MODEL_MAX_SYMS + 1],
    weights: [i16; MODEL_MAX_SYMS + 1],
    idx2sym: [u8; MODEL_MAX_SYMS + 1],
    num_syms: i32,
    thr_weight: i32,
    threshold: i32,
}

impl Model {
    fn new() -> Self {
        Self {
            cum_prob: [0; MODEL_MAX_SYMS + 1],
            weights: [0; MODEL_MAX_SYMS + 1],
            idx2sym: [0; MODEL_MAX_SYMS + 1],
            num_syms: 0,
            thr_weight: 0,
            threshold: 0,
        }
    }

    /// `model_init`.
    fn init(&mut self, num_syms: i32, thr_weight: i32) {
        self.num_syms = num_syms;
        self.thr_weight = thr_weight;
        self.threshold = num_syms.wrapping_mul(thr_weight);
    }

    /// `model_calc_threshold`.
    fn calc_threshold(&self) -> i32 {
        let thr = 2 * self.weights[self.num_syms as usize] as i32 - 1;
        let thr = ((thr >> 1) + 4 * self.cum_prob[0] as i32) / thr;
        thr.min(0x3FFF)
    }

    /// `model_reset`.
    fn reset(&mut self) {
        for i in 0..=self.num_syms as usize {
            self.weights[i] = 1;
            self.cum_prob[i] = (self.num_syms - i as i32) as i16;
        }
        self.weights[0] = 0;
        for i in 0..self.num_syms as usize {
            self.idx2sym[i + 1] = i as u8;
        }
    }

    /// `model_rescale_weights`.
    fn rescale_weights(&mut self) {
        if self.thr_weight == THRESH_ADAPTIVE {
            self.threshold = self.calc_threshold();
        }
        while self.cum_prob[0] as i32 > self.threshold {
            let mut cum_prob = 0i32;
            for i in (0..=self.num_syms as usize).rev() {
                self.cum_prob[i] = cum_prob as i16;
                self.weights[i] = (((self.weights[i] as i32) + 1) >> 1) as i16;
                cum_prob += self.weights[i] as i32;
            }
        }
    }

    /// `ff_mss12_model_update`.
    fn update(&mut self, mut val: i32) {
        if self.weights[val as usize] == self.weights[(val - 1) as usize] {
            let mut i = val;
            while i > 0 && self.weights[(i - 1) as usize] == self.weights[val as usize] {
                i -= 1;
            }
            if i != val {
                self.idx2sym.swap(val as usize, i as usize);
                val = i;
            }
        }
        self.weights[val as usize] = self.weights[val as usize].wrapping_add(1);
        let mut i = val - 1;
        while i >= 0 {
            self.cum_prob[i as usize] = self.cum_prob[i as usize].wrapping_add(1);
            i -= 1;
        }
        self.rescale_weights();
    }
}

#[derive(Clone)]
struct PixContext {
    cache_size: i32,
    num_syms: i32,
    cache: [u8; 12],
    cache_model: Model,
    full_model: Model,
    sec_models: [[Model; 4]; 15],
    special_initial_cache: bool,
}

impl PixContext {
    fn new() -> Self {
        Self {
            cache_size: 0,
            num_syms: 0,
            cache: [0; 12],
            cache_model: Model::new(),
            full_model: Model::new(),
            sec_models: std::array::from_fn(|_| std::array::from_fn(|_| Model::new())),
            special_initial_cache: false,
        }
    }

    /// `pixctx_init`.
    fn init(&mut self, cache_size: i32, full_model_syms: i32, special_initial_cache: bool) {
        self.cache_size = cache_size + 4;
        self.num_syms = cache_size;
        self.special_initial_cache = special_initial_cache;

        self.cache_model.init(self.num_syms + 1, THRESH_LOW);
        self.full_model.init(full_model_syms, THRESH_HIGH);

        let mut idx = 0usize;
        for (order, &count) in SEC_ORDER_SIZES.iter().enumerate() {
            for _ in 0..count {
                for k in 0..4 {
                    self.sec_models[idx][k].init(
                        2 + order as i32,
                        if order > 0 { THRESH_LOW } else { THRESH_ADAPTIVE },
                    );
                }
                idx += 1;
            }
        }
    }

    /// `pixctx_reset`.
    fn reset(&mut self) {
        if !self.special_initial_cache {
            for i in 0..self.cache_size as usize {
                self.cache[i] = i as u8;
            }
        } else {
            self.cache[0] = 1;
            self.cache[1] = 2;
            self.cache[2] = 4;
        }
        self.cache_model.reset();
        self.full_model.reset();
        for i in 0..15 {
            for j in 0..4 {
                self.sec_models[i][j].reset();
            }
        }
    }
}

#[derive(Clone)]
struct SliceContext {
    intra_region: Model,
    inter_region: Model,
    pivot: Model,
    edge_mode: Model,
    split_mode: Model,
    intra_pix_ctx: PixContext,
    inter_pix_ctx: PixContext,
}

impl SliceContext {
    fn new() -> Self {
        Self {
            intra_region: Model::new(),
            inter_region: Model::new(),
            pivot: Model::new(),
            edge_mode: Model::new(),
            split_mode: Model::new(),
            intra_pix_ctx: PixContext::new(),
            inter_pix_ctx: PixContext::new(),
        }
    }

    /// `slicecontext_init`.
    fn init(&mut self, version: i32, full_model_syms: i32) {
        self.intra_region.init(2, THRESH_ADAPTIVE);
        self.inter_region.init(2, THRESH_ADAPTIVE);
        self.split_mode.init(3, THRESH_HIGH);
        self.edge_mode.init(2, THRESH_HIGH);
        self.pivot.init(3, THRESH_LOW);
        self.intra_pix_ctx.init(8, full_model_syms, false);
        self.inter_pix_ctx
            .init(if version != 0 { 3 } else { 2 }, full_model_syms, version != 0);
    }

    /// `ff_mss12_slicecontext_reset`.
    fn reset(&mut self) {
        self.intra_region.reset();
        self.inter_region.reset();
        self.split_mode.reset();
        self.edge_mode.reset();
        self.pivot.reset();
        self.intra_pix_ctx.reset();
        self.inter_pix_ctx.reset();
    }
}

// ---------------------------------------------------------------------------
// Plane views
// ---------------------------------------------------------------------------

/// Read-only view of a plane addressed in picture coordinates. `step` is
/// the byte distance between horizontally adjacent samples (1 for palette
/// and mask planes, 3 for RGB24).
#[derive(Clone, Copy)]
struct PlaneRef<'a> {
    buf: &'a [u8],
    base: isize,
    stride: isize,
    step: isize,
}

impl PlaneRef<'_> {
    #[inline]
    fn off(&self, x: i32, y: i32) -> isize {
        self.base + y as isize * self.stride + x as isize * self.step
    }

    #[inline]
    fn get(&self, x: i32, y: i32) -> u8 {
        get_u8(self.buf, self.off(x, y))
    }
}

/// Mutable plane view with the same addressing model.
struct PlaneMut<'a> {
    buf: &'a mut [u8],
    base: isize,
    stride: isize,
    step: isize,
}

impl<'a> PlaneMut<'a> {
    #[inline]
    fn off(&self, x: i32, y: i32) -> isize {
        self.base + y as isize * self.stride + x as isize * self.step
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, v: u8) {
        let o = self.off(x, y);
        set_u8(self.buf, o, v);
    }

    /// `AV_WB24` at pixel (x, y) of a 3-step plane.
    #[inline]
    fn set24(&mut self, x: i32, y: i32, v: u32) {
        let o = self.off(x, y);
        set_wb24(self.buf, o, v);
    }

    /// Three separate byte writes at pixel (x, y) of a 3-step plane.
    #[inline]
    fn set24_rgb(&mut self, x: i32, y: i32, r: u8, g: u8, b: u8) {
        let o = self.off(x, y);
        set_u8(self.buf, o, r);
        set_u8(self.buf, o + 1, g);
        set_u8(self.buf, o + 2, b);
    }
}

// ---------------------------------------------------------------------------
// MSS12 pixel decoding (mss12.c)
// ---------------------------------------------------------------------------

/// `decode_pixel`.
fn decode_pixel(
    ac: &mut Arith2,
    gb: &mut ByteContext,
    pctx: &mut PixContext,
    ngb: &[u8],
    any_ngb: bool,
) -> Result<i32, i32> {
    if ac.overread > MAX_OVERREAD {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut val = ac.get_model_sym(gb, &mut pctx.cache_model);
    let pix;
    if val < pctx.num_syms {
        if any_ngb {
            let mut idx = 0i32;
            let mut i = 0i32;
            while i < pctx.cache_size {
                let mut j = 0usize;
                while j < ngb.len() {
                    if pctx.cache[i as usize] == ngb[j] {
                        break;
                    }
                    j += 1;
                }
                if j == ngb.len() {
                    if idx == val {
                        break;
                    }
                    idx += 1;
                }
                i += 1;
            }
            val = i.min(pctx.cache_size - 1);
        }
        pix = pctx.cache[val as usize] as i32;
    } else {
        pix = ac.get_model_sym(gb, &mut pctx.full_model);
        let mut i = 0i32;
        while i < pctx.cache_size - 1 {
            if pctx.cache[i as usize] as i32 == pix {
                break;
            }
            i += 1;
        }
        val = i;
    }
    if val != 0 {
        let mut i = val;
        while i > 0 {
            pctx.cache[i as usize] = pctx.cache[(i - 1) as usize];
            i -= 1;
        }
        pctx.cache[0] = pix as u8;
    }
    Ok(pix)
}

/// `decode_pixel_in_context`. `src` is positioned at the current sample.
fn decode_pixel_in_context(
    ac: &mut Arith2,
    gb: &mut ByteContext,
    pctx: &mut PixContext,
    src: PlaneRef<'_>,
    x: i32,
    y: i32,
    has_right: bool,
) -> Result<i32, i32> {
    let mut neighbours = [0u8; 4]; // TOP_LEFT, TOP, TOP_RIGHT, LEFT
    if y == 0 {
        neighbours = [src.get(-1, 0); 4];
    } else {
        neighbours[1] = src.get(0, -1);
        if x == 0 {
            neighbours[0] = neighbours[1];
            neighbours[3] = neighbours[1];
        } else {
            neighbours[0] = src.get(-1, -1);
            neighbours[3] = src.get(-1, 0);
        }
        neighbours[2] = if has_right {
            src.get(1, -1)
        } else {
            neighbours[1]
        };
    }

    let mut sub = 0i32;
    if x >= 2 && src.get(-2, 0) == neighbours[3] {
        sub = 1;
    }
    if y >= 2 && src.get(0, -2) == neighbours[1] {
        sub |= 2;
    }

    let mut ref_pix = [0u8; 4];
    let mut nlen = 1usize;
    ref_pix[0] = neighbours[0];
    for i in 1..4 {
        let mut j = 0usize;
        while j < nlen {
            if ref_pix[j] == neighbours[i] {
                break;
            }
            j += 1;
        }
        if j == nlen {
            ref_pix[nlen] = neighbours[i];
            nlen += 1;
        }
    }

    let layer = match nlen {
        1 => 0,
        2 => {
            if neighbours[1] == neighbours[0] {
                if neighbours[2] == neighbours[0] {
                    1
                } else if neighbours[3] == neighbours[0] {
                    2
                } else {
                    3
                }
            } else if neighbours[2] == neighbours[0] {
                if neighbours[3] == neighbours[0] {
                    4
                } else {
                    5
                }
            } else if neighbours[3] == neighbours[0] {
                6
            } else {
                7
            }
        }
        3 => {
            if neighbours[1] == neighbours[0] {
                8
            } else if neighbours[2] == neighbours[0] {
                9
            } else if neighbours[3] == neighbours[0] {
                10
            } else if neighbours[2] == neighbours[1] {
                11
            } else if neighbours[1] == neighbours[3] {
                12
            } else {
                13
            }
        }
        _ => 14,
    };

    let pix = ac.get_model_sym(gb, &mut pctx.sec_models[layer][sub as usize]);
    if (pix as usize) < nlen {
        Ok(ref_pix[pix as usize] as i32)
    } else {
        decode_pixel(ac, gb, pctx, &ref_pix[..nlen], true)
    }
}

// ---------------------------------------------------------------------------
// MSS12 frame state (MSS12Context + SliceContext)
// ---------------------------------------------------------------------------

struct Mss12Frame<'a> {
    width: i32,
    height: i32,
    pal: &'a [u32; 256],
    pal_stride: isize,
    mask_stride: isize,
    rgb_stride: isize,
    rgb_base: isize,
    keyframe: bool,
    mv_x: i32,
    mv_y: i32,
    pal_pic: &'a mut [u8],
    last_pal_pic: &'a [u8],
    mask: &'a mut [u8],
    rgb_pic: &'a mut [u8],
    last_rgb_pic: Option<&'a [u8]>,
    depth: i32,
}

impl Mss12Frame<'_> {
    #[inline]
    fn pal_at(&self, x: i32, y: i32) -> PlaneRef<'_> {
        PlaneRef {
            buf: self.pal_pic,
            base: y as isize * self.pal_stride + x as isize,
            stride: self.pal_stride,
            step: 1,
        }
    }

    #[inline]
    fn mask_at(&self, x: i32, y: i32) -> PlaneRef<'_> {
        PlaneRef {
            buf: self.mask,
            base: y as isize * self.mask_stride + x as isize,
            stride: self.mask_stride,
            step: 1,
        }
    }

    #[inline]
    fn pal_set(&mut self, x: i32, y: i32, v: u8) {
        let o = y as isize * self.pal_stride + x as isize;
        set_u8(self.pal_pic, o, v);
    }

    #[inline]
    fn mask_set(&mut self, x: i32, y: i32, v: u8) {
        let o = y as isize * self.mask_stride + x as isize;
        set_u8(self.mask, o, v);
    }

    #[inline]
    fn rgb_set24(&mut self, x: i32, y: i32, v: u32) {
        let o = self.rgb_base + y as isize * self.rgb_stride + x as isize * 3;
        set_wb24(self.rgb_pic, o, v);
    }

    #[inline]
    fn rgb_get24(&self, x: i32, y: i32) -> [u8; 3] {
        let o = self.rgb_base + y as isize * self.rgb_stride + x as isize * 3;
        [
            get_u8(self.rgb_pic, o),
            get_u8(self.rgb_pic, o + 1),
            get_u8(self.rgb_pic, o + 2),
        ]
    }

    #[inline]
    fn last_rgb24(&self, x: i32, y: i32) -> [u8; 3] {
        match self.last_rgb_pic {
            Some(buf) => {
                let o = self.rgb_base + y as isize * self.rgb_stride + x as isize * 3;
                [get_u8(buf, o), get_u8(buf, o + 1), get_u8(buf, o + 2)]
            }
            None => self.rgb_get24(x, y),
        }
    }

    #[inline]
    fn last_pal(&self, x: i32, y: i32) -> u8 {
        get_u8(self.last_pal_pic, y as isize * self.pal_stride + x as isize)
    }

    /// `decode_region` writing palette + RGB.
    fn decode_region(
        &mut self,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        pctx: &mut PixContext,
    ) -> Result<(), i32> {
        for j in 0..height {
            for i in 0..width {
                let p = if i == 0 && j == 0 {
                    decode_pixel(ac, gb, pctx, &[], false)?
                } else {
                    let src = self.pal_at(x + i, y + j);
                    decode_pixel_in_context(ac, gb, pctx, src, i, j, width - i - 1 != 0)?
                };
                if p < 0 {
                    return Err(p);
                }
                self.pal_set(x + i, y + j, p as u8);
                let c = self.pal[p as usize];
                self.rgb_set24(x + i, y + j, c);
            }
        }
        Ok(())
    }

    /// `decode_region` writing the mask plane only (rgb_dst == NULL).
    fn decode_region_mask(
        &mut self,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        pctx: &mut PixContext,
    ) -> Result<(), i32> {
        for j in 0..height {
            for i in 0..width {
                let p = if i == 0 && j == 0 {
                    decode_pixel(ac, gb, pctx, &[], false)?
                } else {
                    let src = self.mask_at(x + i, y + j);
                    decode_pixel_in_context(ac, gb, pctx, src, i, j, width - i - 1 != 0)?
                };
                if p < 0 {
                    return Err(p);
                }
                self.mask_set(x + i, y + j, p as u8);
            }
        }
        Ok(())
    }

    /// `copy_rectangles`.
    fn copy_rectangles(&mut self, x: i32, y: i32, width: i32, height: i32) {
        if self.last_rgb_pic.is_none() {
            return;
        }
        for j in y..y + height {
            for i in x..x + width {
                let v = self.last_pal(i, j);
                self.pal_set(i, j, v);
                let c = self.last_rgb24(i, j);
                let o = self.rgb_base + j as isize * self.rgb_stride + i as isize * 3;
                set_u8(self.rgb_pic, o, c[0]);
                set_u8(self.rgb_pic, o + 1, c[1]);
                set_u8(self.rgb_pic, o + 2, c[2]);
            }
        }
    }

    /// `motion_compensation`.
    fn motion_compensation(&mut self, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        if x + self.mv_x < 0
            || x + self.mv_x + width > self.width
            || y + self.mv_y < 0
            || y + self.mv_y + height > self.height
        {
            return Err(-1);
        }
        let sx = x + self.mv_x;
        let sy = y + self.mv_y;
        for j in 0..height {
            let dy = y + j;
            let syj = sy + j;
            if self.last_rgb_pic.is_some() {
                // Source is the previous frame buffer.
                let src_pal = self.last_pal_pic;
                let src_rgb = self.last_rgb_pic.unwrap();
                for i in 0..width {
                    let v = get_u8(src_pal, syj as isize * self.pal_stride + (sx + i) as isize);
                    self.pal_set(x + i, dy, v);
                }
                let so = self.rgb_base + syj as isize * self.rgb_stride + sx as isize * 3;
                let doff = self.rgb_base + dy as isize * self.rgb_stride + x as isize * 3;
                let n = width as usize * 3;
                for k in 0..n {
                    let v = get_u8(src_rgb, so + k as isize);
                    set_u8(self.rgb_pic, doff + k as isize, v);
                }
            } else {
                // memmove inside the current frame buffer.
                let so = syj as isize * self.pal_stride + sx as isize;
                let doff = dy as isize * self.pal_stride + x as isize;
                if so >= 0 && doff >= 0 {
                    let (s, d) = (so as usize, doff as usize);
                    let n = width as usize;
                    if s + n <= self.pal_pic.len() && d + n <= self.pal_pic.len() {
                        self.pal_pic.copy_within(s..s + n, d);
                    }
                }
                let so = self.rgb_base + syj as isize * self.rgb_stride + sx as isize * 3;
                let doff = self.rgb_base + dy as isize * self.rgb_stride + x as isize * 3;
                if so >= 0 && doff >= 0 {
                    let (s, d) = (so as usize, doff as usize);
                    let n = width as usize * 3;
                    if s + n <= self.rgb_pic.len() && d + n <= self.rgb_pic.len() {
                        self.rgb_pic.copy_within(s..s + n, d);
                    }
                }
            }
        }
        Ok(())
    }

    /// `decode_region_masked`.
    fn decode_region_masked(
        &mut self,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        pctx: &mut PixContext,
    ) -> Result<(), i32> {
        for j in 0..height {
            for i in 0..width {
                let ax = x + i;
                let ay = y + j;
                let mask = get_u8(self.mask, ay as isize * self.mask_stride + ax as isize);
                if mask == 0x02 {
                    self.copy_rectangles(ax, ay, 1, 1);
                } else if mask == 0x04 {
                    self.motion_compensation(ax, ay, 1, 1)?;
                } else if mask != 0x80 {
                    let p = if i == 0 && j == 0 {
                        decode_pixel(ac, gb, pctx, &[], false)?
                    } else {
                        let src = self.pal_at(ax, ay);
                        decode_pixel_in_context(ac, gb, pctx, src, i, j, width - i - 1 != 0)?
                    };
                    if p < 0 {
                        return Err(p);
                    }
                    self.pal_set(ax, ay, p as u8);
                    let c = self.pal[p as usize];
                    self.rgb_set24(ax, ay, c);
                }
            }
        }
        Ok(())
    }

    /// `decode_region_intra`.
    fn decode_region_intra(
        &mut self,
        sc: &mut SliceContext,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut sc.intra_region);
        if mode == 0 {
            let pix = decode_pixel(ac, gb, &mut sc.intra_pix_ctx, &[], false)?;
            if pix < 0 {
                return Err(pix);
            }
            let rgb_pix = self.pal[pix as usize];
            for j in 0..height {
                for i in 0..width {
                    self.pal_set(x + i, y + j, pix as u8);
                    self.rgb_set24(x + i, y + j, rgb_pix);
                }
            }
            Ok(())
        } else {
            self.decode_region(ac, gb, x, y, width, height, &mut sc.intra_pix_ctx)
        }
    }

    /// `decode_region_inter`.
    fn decode_region_inter(
        &mut self,
        sc: &mut SliceContext,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut sc.inter_region);
        if mode == 0 {
            let mode = decode_pixel(ac, gb, &mut sc.inter_pix_ctx, &[], false)?;
            if mode < 0 {
                return Err(mode);
            }
            match mode {
                0x02 => self.copy_rectangles(x, y, width, height),
                0x04 => return self.motion_compensation(x, y, width, height),
                0x80 => {}
                _ => return self.decode_region_intra(sc, ac, gb, x, y, width, height),
            }
        } else {
            if self
                .decode_region_mask(ac, gb, x, y, width, height, &mut sc.inter_pix_ctx)
                .is_err()
            {
                return Err(-1);
            }
            return self.decode_region_masked(ac, gb, x, y, width, height, &mut sc.intra_pix_ctx);
        }
        Ok(())
    }

    /// `decode_pivot`.
    fn decode_pivot(
        sc: &mut SliceContext,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        base: i32,
    ) -> Result<i32, i32> {
        let inv = ac.get_model_sym(gb, &mut sc.edge_mode);
        let mut val = ac.get_model_sym(gb, &mut sc.pivot) + 1;
        if val > 2 {
            if (base + 1) / 2 - 2 <= 0 {
                return Err(-1);
            }
            val = ac.get_number(gb, (base + 1) / 2 - 2) + 3;
        }
        if val as u32 >= base as u32 {
            return Err(-1);
        }
        Ok(if inv != 0 { base - val } else { val })
    }

    /// `ff_mss12_decode_rect`.
    fn decode_rect(
        &mut self,
        sc: &mut SliceContext,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), i32> {
        if ac.overread > MAX_OVERREAD {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.depth > 1024 {
            // Upstream recurses without a bound; cap to stay stack-safe.
            return Err(AVERROR_INVALIDDATA);
        }
        self.depth += 1;
        let r = self.decode_rect_inner(sc, ac, gb, x, y, width, height);
        self.depth -= 1;
        r
    }

    fn decode_rect_inner(
        &mut self,
        sc: &mut SliceContext,
        ac: &mut Arith2,
        gb: &mut ByteContext,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
    ) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut sc.split_mode);
        match mode {
            0 => {
                let pivot = Self::decode_pivot(sc, ac, gb, height)?;
                if pivot < 1 {
                    return Err(-1);
                }
                self.decode_rect(sc, ac, gb, x, y, width, pivot)?;
                self.decode_rect(sc, ac, gb, x, y + pivot, width, height - pivot)
            }
            1 => {
                let pivot = Self::decode_pivot(sc, ac, gb, width)?;
                if pivot < 1 {
                    return Err(-1);
                }
                self.decode_rect(sc, ac, gb, x, y, pivot, height)?;
                self.decode_rect(sc, ac, gb, x + pivot, y, width - pivot, height)
            }
            2 => {
                if self.keyframe {
                    self.decode_region_intra(sc, ac, gb, x, y, width, height)
                } else {
                    self.decode_region_inter(sc, ac, gb, x, y, width, height)
                }
            }
            _ => Err(-1),
        }
    }
}

// ---------------------------------------------------------------------------
// MSS2 DSP (mss2dsp.c)
// ---------------------------------------------------------------------------

/// `mss2_blit_wmv9_template`.
#[allow(clippy::too_many_arguments)]
fn mss2_blit_wmv9_template(
    dst: &mut PlaneMut,
    gray: bool,
    use_mask: bool,
    maskcolor: i32,
    mut mask: Option<PlaneRef>,
    mut srcy: Option<PlaneRef>,
    mut srcu: Option<PlaneRef>,
    mut srcv: Option<PlaneRef>,
    w: i32,
    h: i32,
) {
    for r in 0..h {
        let mut j = 0i32;
        for i in 0..w {
            if !use_mask || mask.map(|m| m.get(i, 0) as i32) == Some(maskcolor) {
                if gray {
                    dst.set24(i, 0, 0x0080_8080);
                } else if let (Some(yv), Some(uv), Some(vv)) = (srcy, srcu, srcv) {
                    let y = yv.get(i, 0) as i32;
                    let u = uv.get(j, 0) as i32 - 128;
                    let v = vv.get(j, 0) as i32 - 128;
                    let r_ = y + ((91881 * v + 32768) >> 16);
                    let g_ = y + ((-22554 * u - 46802 * v + 32768) >> 16);
                    let b_ = y + ((116130 * u + 32768) >> 16);
                    dst.set24_rgb(
                        i,
                        0,
                        av_clip_uint8(r_),
                        av_clip_uint8(g_),
                        av_clip_uint8(b_),
                    );
                }
            }
            j += i & 1;
        }
        dst.base += dst.stride;
        if let Some(m) = mask {
            mask = Some(PlaneRef {
                base: m.base + m.stride,
                ..m
            });
        }
        if let Some(s) = srcy {
            srcy = Some(PlaneRef {
                base: s.base + s.stride,
                ..s
            });
        }
        if r & 1 != 0 {
            if let Some(s) = srcu {
                srcu = Some(PlaneRef {
                    base: s.base + s.stride,
                    ..s
                });
            }
            if let Some(s) = srcv {
                srcv = Some(PlaneRef {
                    base: s.base + s.stride,
                    ..s
                });
            }
        }
    }
}

/// `mss2_blit_wmv9_c`. Only reachable from the WMV9 rectangle path, which
/// is rejected (see module docs); kept for the DSP unit tests.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn mss2_blit_wmv9(
    dst: &mut PlaneMut,
    srcy: PlaneRef,
    srcu: PlaneRef,
    srcv: PlaneRef,
    w: i32,
    h: i32,
) {
    mss2_blit_wmv9_template(dst, false, false, 0, None, Some(srcy), Some(srcu), Some(srcv), w, h);
}

/// `mss2_blit_wmv9_masked_c`. Only reachable from the WMV9 rectangle path
/// (rejected); kept for the DSP unit tests.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
fn mss2_blit_wmv9_masked(
    dst: &mut PlaneMut,
    maskcolor: i32,
    mask: PlaneRef,
    srcy: PlaneRef,
    srcu: PlaneRef,
    srcv: PlaneRef,
    w: i32,
    h: i32,
) {
    mss2_blit_wmv9_template(
        dst,
        false,
        true,
        maskcolor,
        Some(mask),
        Some(srcy),
        Some(srcu),
        Some(srcv),
        w,
        h,
    );
}

/// `mss2_gray_fill_masked_c`.
fn mss2_gray_fill_masked(
    dst: &mut PlaneMut,
    maskcolor: i32,
    mask: PlaneRef,
    w: i32,
    h: i32,
) {
    mss2_blit_wmv9_template(dst, true, true, maskcolor, Some(mask), None, None, None, w, h);
}

/// `upsample_plane_c`. Only reachable from the WMV9 rectangle path
/// (rejected); kept for the DSP unit tests.
#[allow(dead_code)]
fn upsample_plane(plane: &mut [u8], plane_stride: isize, w: i32, h: i32) {
    if w == 0 || h == 0 {
        return;
    }
    let w = w + (w & 1);
    let h = h + (h & 1);
    let stride = plane_stride;

    let mut j = h - 1;
    // memcpy(plane + stride*j, plane + stride*(j>>1), w);
    let src = (stride * (j >> 1) as isize) as usize;
    let dst = (stride * j as isize) as usize;
    let n = w as usize;
    if src + n <= plane.len() && dst + n <= plane.len() {
        plane.copy_within(src..src + n, dst);
    }

    j -= 2;
    while j > 0 {
        for i in (0..=((w - 1) >> 1) as isize).rev() {
            let i = i as usize;
            let a = get_u8(plane, stride * ((j + 1) >> 1) as isize + i as isize) as i32;
            let b = get_u8(plane, stride * (j >> 1) as isize + i as isize) as i32;
            set_u8(plane, stride * (j + 1) as isize + i as isize, ((3 * a + b + 2) >> 2) as u8);
            set_u8(plane, stride * j as isize + i as isize, ((a + 3 * b + 2) >> 2) as u8);
        }
        j -= 2;
    }

    let mut j = h - 1;
    while j >= 0 {
        let row_base = stride * j as isize;
        let mut i = w - 1;
        let v = get_u8(plane, row_base + (i >> 1) as isize);
        set_u8(plane, row_base + i as isize, v);
        i -= 2;
        while i > 0 {
            let a = get_u8(plane, row_base + (i >> 1) as isize) as i32;
            let b = get_u8(plane, row_base + ((i + 1) >> 1) as isize) as i32;
            set_u8(plane, row_base + i as isize, ((3 * a + b + 1) >> 2) as u8);
            set_u8(plane, row_base + i as isize + 1, ((a + 3 * b + 1) >> 2) as u8);
            i -= 2;
        }
        j -= 1;
    }
}

// ---------------------------------------------------------------------------
// MSS2-specific helpers (mss2.c)
// ---------------------------------------------------------------------------

/// `decode_pal_v2`: returns the number of bytes consumed, or an error.
fn decode_pal_v2(pal: &mut [u32; 256], free_colours: i32, buf: &[u8]) -> Result<i32, i32> {
    if free_colours == 0 {
        return Ok(0);
    }
    let base = (256 - free_colours) as usize;
    let ncol = match buf.first() {
        Some(&b) => b as i32,
        None => return Err(AVERROR_INVALIDDATA),
    };
    if ncol > free_colours || (buf.len() as i32) < 2 + ncol * 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    for i in 0..ncol as usize {
        let o = 1 + 3 * i;
        pal[base + i] =
            ((buf[o] as u32) << 16) | ((buf[o + 1] as u32) << 8) | buf[o + 2] as u32;
    }
    Ok(1 + ncol * 3)
}

/// `decode_555`.
fn decode_555(
    gb: &mut ByteContext,
    dst: &mut [u8],
    base: isize,
    stride: isize,
    keyframe: bool,
    mut w: i32,
    mut h: i32,
) -> Result<(), i32> {
    let mut last_symbol = 0i32;
    let mut repeat = 0i32;
    let mut prev_avail = false;
    let mut x0 = 0i32;
    let mut y0 = 0i32;

    if !keyframe {
        let mut read_pair = || {
            let a0 = gb.get_byte() << 4;
            let t = gb.get_byte();
            let a = a0 | (t >> 4);
            let b = ((t & 0xF) << 8) | gb.get_byte();
            (a, b)
        };
        let (x, endx) = read_pair();
        let (y, endy) = read_pair();
        if endx >= w || endy >= h || x > endx || y > endy {
            return Err(AVERROR_INVALIDDATA);
        }
        x0 = x;
        y0 = y;
        w = endx - x + 1;
        h = endy - y + 1;
        if y > 0 {
            prev_avail = true;
        }
    }
    if h < 1 || w < 1 {
        return Ok(());
    }

    for row in 0..h {
        let mut px = 0i32;
        loop {
            let cond = repeat < 1;
            repeat -= 1;
            if cond {
                let b = gb.get_byte();
                if b < 128 {
                    last_symbol = (b << 8) | gb.get_byte();
                } else if b > 129 {
                    repeat = 0;
                    let mut bb = b;
                    while bb > 130 {
                        if repeat >= (i32::MAX >> 8) - 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        repeat = (repeat << 8) + gb.get_byte() + 1;
                        bb -= 1;
                    }
                    if last_symbol == -2 {
                        let skip = (repeat as u32 as i64).min((w - px) as i64) as i32;
                        repeat -= skip;
                        px += skip;
                    }
                } else {
                    last_symbol = 127 - b;
                }
            }
            let o = base + (y0 + row) as isize * stride + (x0 + px) as isize * 2;
            if last_symbol >= 0 {
                set_u16(dst, o, last_symbol as u16);
            } else if last_symbol == -1 && prev_avail {
                let v = get_u16(dst, o - stride);
                set_u16(dst, o, v);
            }
            px += 1;
            if px >= w {
                break;
            }
        }
        prev_avail = true;
    }
    Ok(())
}

/// `decode_rle` (mss2.c). Palette and RGB destinations share picture
/// coordinates; strides are in bytes.
#[allow(clippy::too_many_arguments)]
fn decode_rle(
    gb: &mut GetBitContext,
    pal_dst: &mut [u8],
    pal_stride: isize,
    rgb_dst: &mut [u8],
    rgb_base: isize,
    rgb_stride: isize,
    pal: &[u32; 256],
    keyframe: bool,
    kf_split: i32,
    slice: i32,
    w0: i32,
    h0: i32,
) -> Result<(), i32> {
    let mut bits = [0u8; 270];
    let mut codes = [0u32; 270];
    let alphabet_size = 270 - keyframe as usize;

    let mut current_length = 0i32;
    let mut read_codes = 0i32;
    let mut next_code = 0i32;
    let mut current_codes = 0i32;

    let (mut x0, mut y0) = (0i32, 0i32);
    let mut w = w0;
    let mut h = h0;
    let mut prev_avail = false;

    if !keyframe {
        let x = gb.get_bits(12) as i32;
        let y = gb.get_bits(12) as i32;
        let clipw = gb.get_bits(12) as i32 + 1;
        let cliph = gb.get_bits(12) as i32 + 1;
        if x + clipw > w || y + cliph > h {
            return Err(AVERROR_INVALIDDATA);
        }
        x0 = x;
        y0 = y;
        w = clipw;
        h = cliph;
        if y > 0 {
            prev_avail = true;
        }
    } else if slice > 0 {
        y0 = kf_split;
        h -= kf_split;
        prev_avail = true;
    } else {
        h = kf_split;
    }
    if h < 1 || w < 1 {
        return Ok(());
    }

    // read explicit codes
    loop {
        while current_codes > 0 {
            current_codes -= 1;
            let mut symbol = gb.get_bits(8) as i32;
            if symbol >= 204 - keyframe as i32 {
                symbol += 14 - keyframe as i32;
            } else if symbol > 189 {
                symbol = gb.get_bits1() as i32 + (symbol << 1) - 190;
            }
            if !(0..270).contains(&symbol) {
                return Err(AVERROR_INVALIDDATA);
            }
            let s = symbol as usize;
            if bits[s] != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            bits[s] = current_length as u8;
            codes[s] = next_code as u32;
            next_code += 1;
            read_codes += 1;
        }
        current_length += 1;
        next_code <<= 1;
        if current_length > 30 {
            return Err(AVERROR_INVALIDDATA);
        }
        let remaining_codes = shl32(1, current_length) - next_code;
        let nbits = av_ceil_log2(remaining_codes.wrapping_add(1)).clamp(0, 32);
        current_codes = gb.get_bits(nbits) as i32;
        if current_length > 22 || current_codes > remaining_codes {
            return Err(AVERROR_INVALIDDATA);
        }
        if current_codes == remaining_codes {
            break;
        }
    }

    let remaining_codes = alphabet_size as i32 - read_codes;
    let mut surplus;
    loop {
        surplus = shl32(2, current_length) - (next_code << 1) - remaining_codes;
        if surplus < 0 {
            current_length += 1;
            next_code <<= 1;
            if current_length > 30 {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            break;
        }
    }

    for i in 0..alphabet_size {
        if bits[i] == 0 {
            if surplus == 0 {
                current_length += 1;
                next_code <<= 1;
                if current_length > 30 {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
            surplus -= 1;
            bits[i] = current_length as u8;
            codes[i] = next_code as u32;
            next_code += 1;
        }
    }

    if current_length > 30 || next_code != shl32(1, current_length) {
        return Err(AVERROR_INVALIDDATA);
    }

    let vlc = VlcTable::init_from_codes(9, &bits[..alphabet_size], &codes[..alphabet_size])
        .map_err(|_| AVERROR_INVALIDDATA)?;

    // frame decode
    let mut last_symbol = 0i32;
    let mut repeat = 0i32;
    for row in 0..h {
        let mut px = 0i32;
        loop {
            let cond = repeat < 1;
            repeat -= 1;
            if cond {
                let b = vlc.get_vlc2(gb, 3);
                if b < 256 {
                    last_symbol = b;
                } else if b < 268 {
                    let mut bb = b - 256;
                    if bb == 11 {
                        bb = gb.get_bits(4) as i32 + 10;
                    }
                    if bb == 0 {
                        repeat = 0;
                    } else {
                        repeat = gb.get_bits(bb.clamp(0, 32)) as i32;
                    }
                    repeat += shl32(1, bb) - 1;
                    if last_symbol == -2 {
                        let skip = repeat.min(w - px);
                        repeat -= skip;
                        px += skip;
                    }
                } else {
                    last_symbol = 267 - b;
                }
            }
            let py = y0 + row;
            if last_symbol >= 0 {
                let sy = last_symbol as usize;
                set_u8(pal_dst, py as isize * pal_stride + (x0 + px) as isize, sy as u8);
                let c = pal[sy];
                set_wb24(
                    rgb_dst,
                    rgb_base + py as isize * rgb_stride + (x0 + px) as isize * 3,
                    c,
                );
            } else if last_symbol == -1 && prev_avail {
                let o = py as isize * pal_stride + (x0 + px) as isize;
                let v = get_u8(pal_dst, o - pal_stride);
                set_u8(pal_dst, o, v);
                let ro = rgb_base + py as isize * rgb_stride + (x0 + px) as isize * 3;
                let r = [
                    get_u8(rgb_dst, ro - rgb_stride),
                    get_u8(rgb_dst, ro - rgb_stride + 1),
                    get_u8(rgb_dst, ro - rgb_stride + 2),
                ];
                set_u8(rgb_dst, ro, r[0]);
                set_u8(rgb_dst, ro + 1, r[1]);
                set_u8(rgb_dst, ro + 2, r[2]);
            }
            px += 1;
            if px >= w {
                break;
            }
        }
        prev_avail = true;
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct Rect {
    coded: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

#[derive(Clone, Copy)]
struct Rect2 {
    left: i32,
    right: i32,
    top: i32,
    bottom: i32,
}

/// `calc_draw_region`.
fn calc_draw_region(draw: &mut Rect2, rect: &Rect2) {
    // COMPARE(top, bottom, left, right)
    if rect.top <= draw.top && rect.bottom >= draw.bottom {
        if rect.left <= draw.left && rect.right >= draw.left {
            draw.left = rect.right.min(draw.right);
        }
        if rect.right >= draw.right {
            if rect.left >= draw.left {
                if rect.left < draw.right {
                    draw.right = rect.left;
                }
            } else {
                draw.right = draw.left;
            }
        }
    }
    // COMPARE(left, right, top, bottom) -- the macro substitutes names,
    // so this second expansion genuinely mixes fields; keep it literal.
    if rect.left <= draw.left && rect.right >= draw.bottom {
        if rect.top <= draw.left && rect.bottom >= draw.left {
            draw.left = rect.bottom.min(draw.right);
        }
        if rect.bottom >= draw.right {
            if rect.top >= draw.left {
                if rect.top < draw.right {
                    draw.right = rect.top;
                }
            } else {
                draw.right = draw.left;
            }
        }
    }
}

/// `calc_split_position`.
fn calc_split_position(split_position: i32, rect: &Rect2, height: i32) -> i32 {
    let mut sp = split_position;
    if rect.top != 0 || rect.bottom != height {
        sp = rect.top + split_position * (rect.bottom - rect.top) / height;
    }
    av_clip(sp, rect.top + 1, rect.bottom - 1)
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

pub struct Mss2Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,

    pal: [u32; 256],
    pal_pic: Vec<u8>,
    last_pal_pic: Vec<u8>,
    pal_stride: usize,
    mask: Vec<u8>,
    mask_stride: usize,
    last_rgb: Vec<u8>,
    last_rgb_valid: bool,
    last_pic_format: i32,
    linesize: usize,

    free_colours: i32,
    keyframe: bool,
    mv_x: i32,
    mv_y: i32,
    corrupted: bool,
    slice_split: i32,
    full_model_syms: i32,
    split_position: i32,
    sc: [SliceContext; 2],
}

impl Default for Mss2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mss2Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pal: [0; 256],
            pal_pic: Vec::new(),
            last_pal_pic: Vec::new(),
            pal_stride: 0,
            mask: Vec::new(),
            mask_stride: 0,
            last_rgb: Vec::new(),
            last_rgb_valid: false,
            last_pic_format: -1,
            linesize: 0,
            free_colours: 0,
            keyframe: false,
            mv_x: 0,
            mv_y: 0,
            corrupted: true,
            slice_split: 0,
            full_model_syms: 0,
            split_position: 0,
            sc: [SliceContext::new(), SliceContext::new()],
        }
    }

    fn frame_size(&self) -> usize {
        self.linesize.max(1) * self.height.max(1) as usize
    }

    fn rgb_base(&self) -> isize {
        self.linesize as isize * (self.height as isize - 1)
    }

    fn rgb_stride(&self) -> isize {
        -(self.linesize as isize)
    }

    /// `ff_mss12_decode_init` (version 1) plus the mss2 init tail.
    fn init_mss12(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 52 + 256 * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let rb32 = |o: usize| u32::from_be_bytes([ed[o], ed[o + 1], ed[o + 2], ed[o + 3]]);
        if rb32(0) < ed.len() as u32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let coded_width = rb32(20).max(par.width.max(0) as u32) as i32;
        let coded_height = rb32(24).max(par.height.max(0) as u32) as i32;
        if coded_width > 4096 || coded_height > 4096 {
            return Err(AVERROR_INVALIDDATA);
        }
        if coded_width < 1 || coded_height < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        // version == 1: `version != AV_RB32(extradata + 4) > 1`
        if rb32(4) <= 1 {
            return Err(-1);
        }
        self.free_colours = rb32(48) as i32;
        if !(0..=256).contains(&self.free_colours) {
            return Err(AVERROR_INVALIDDATA);
        }
        if ed.len() < 60 + 256 * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.slice_split = rb32(52) as i32;
        let full = rb32(56) as i32;
        if !(2..=256).contains(&full) {
            return Err(AVERROR_INVALIDDATA);
        }
        self.full_model_syms = full;
        for i in 0..256 {
            let o = 52 + 8 + i * 3;
            self.pal[i] = 0xFF00_0000 | ((ed[o] as u32) << 16) | ((ed[o + 1] as u32) << 8) | ed[o + 2] as u32;
        }
        self.width = par.width;
        self.height = par.height;
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.mask_stride = (self.width as usize + 15) & !15;
        self.pal_stride = self.mask_stride;
        self.mask = vec![0u8; self.mask_stride * self.height as usize];
        self.pal_pic = vec![0u8; self.pal_stride * self.height as usize];
        self.last_pal_pic = vec![0u8; self.pal_stride * self.height as usize];
        self.sc[0].init(1, self.full_model_syms);
        if self.slice_split != 0 {
            self.sc[1].init(1, self.full_model_syms);
        }
        self.corrupted = true;
        self.opened = true;
        Ok(())
    }

    /// `mss2_decode_frame`.
    fn decode_packet(&mut self, data: &[u8]) -> Result<(), i32> {
        let mut gb = GetBitContext::init_get_bits(data);

        let keyframe = gb.get_bits1() != 0;
        if keyframe {
            gb.skip_bits(7);
        }
        let has_wmv9 = gb.get_bits1() != 0;
        let has_mv = if keyframe { false } else { gb.get_bits1() != 0 };
        let is_rle = gb.get_bits1() != 0;
        let is_555 = is_rle && gb.get_bits1() != 0;

        if self.slice_split > 0 {
            self.split_position = self.slice_split;
        } else if self.slice_split < 0 {
            if gb.get_bits1() != 0 {
                if gb.get_bits1() != 0 {
                    if gb.get_bits1() != 0 {
                        self.split_position = gb.get_bits(16) as i32;
                    } else {
                        self.split_position = gb.get_bits(12) as i32;
                    }
                } else {
                    self.split_position = (gb.get_bits(8) as i32) << 4;
                }
            } else if keyframe {
                self.split_position = self.height / 2;
            }
        } else {
            self.split_position = self.height;
        }

        if self.slice_split != 0
            && (self.split_position < 1 - is_555 as i32
                || self.split_position > self.height - 1)
        {
            return Err(AVERROR_INVALIDDATA);
        }

        gb.align_get_bits();
        let skip = (gb.get_bits_count() >> 3) as usize;
        let mut buf: &[u8] = data.get(skip..).unwrap_or(&[]);
        let mut buf_size = data.len() as i32 - skip as i32;

        if buf_size < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        if is_555 && (has_wmv9 || has_mv || (self.slice_split != 0 && self.split_position != 0)) {
            return Err(AVERROR_INVALIDDATA);
        }

        let fmt = if is_555 {
            AV_PIX_FMT_RGB555LE
        } else {
            AV_PIX_FMT_RGB24
        };
        if self.last_pic_format != fmt {
            self.last_rgb.clear();
            self.last_rgb_valid = false;
            self.last_pic_format = -1;
        }
        self.linesize = if is_555 {
            self.width as usize * 2
        } else {
            self.width as usize * 3
        };

        let mut wmv9_rects = [Rect::default(); MAX_WMV9_RECTANGLES];
        let mut used_rects = 0usize;
        let mut implicit_rect = false;
        let mut wmv9_mask = -1i32;

        if has_wmv9 {
            let mut gb2 = ByteContext::new(buf, ARITH2_PADDING);
            let mut ac = Arith2::init(&mut gb2);
            implicit_rect = ac.get_bit(&mut gb2) == 0;
            while ac.get_bit(&mut gb2) != 0 {
                if used_rects == MAX_WMV9_RECTANGLES {
                    return Err(AVERROR_INVALIDDATA);
                }
                if used_rects == 0 {
                    wmv9_rects[used_rects].x = ac.get_number(&mut gb2, self.width);
                } else {
                    let prev = wmv9_rects[used_rects - 1].x;
                    wmv9_rects[used_rects].x =
                        ac.get_number(&mut gb2, self.width - prev) + prev;
                }
                let r = &mut wmv9_rects[used_rects];
                r.y = ac.get_number(&mut gb2, self.height);
                r.w = ac.get_number(&mut gb2, self.width - r.x) + 1;
                r.h = ac.get_number(&mut gb2, self.height - r.y) + 1;
                used_rects += 1;
            }
            if implicit_rect && used_rects > 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            if implicit_rect {
                wmv9_rects[0] = Rect {
                    coded: 0,
                    x: 0,
                    y: 0,
                    w: self.width,
                    h: self.height,
                };
                used_rects = 1;
            }
            for i in 0..used_rects {
                if !implicit_rect && ac.get_bit(&mut gb2) != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if i == 0 {
                    wmv9_mask = ac.get_bit(&mut gb2) - 1;
                    if wmv9_mask == 0 {
                        wmv9_mask = ac.get_number(&mut gb2, 256);
                    }
                }
                wmv9_rects[i].coded = ac.get_number(&mut gb2, 2);
            }
            let consumed = ac.get_consumed_bytes(&gb2);
            if consumed < 0 || consumed as usize >= buf.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            buf = &buf[consumed as usize..];
            buf_size -= consumed;
            if buf_size < 1 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.mv_x = 0;
        self.mv_y = 0;
        if keyframe && !is_555 {
            let used = decode_pal_v2(&mut self.pal, self.free_colours, buf)?;
            let used = used as usize;
            if used > buf.len() {
                return Err(AVERROR_INVALIDDATA);
            }
            buf = &buf[used..];
            buf_size -= used as i32;
        } else if has_mv {
            if buf.len() < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.mv_x = u16::from_be_bytes([buf[0], buf[1]]) as i32 - self.width;
            self.mv_y = u16::from_be_bytes([buf[2], buf[3]]) as i32 - self.height;
            buf = &buf[4..];
            buf_size -= 4;
        }

        let mv_neg = self.mv_x < 0 || self.mv_y < 0;
        if mv_neg {
            std::mem::swap(&mut self.pal_pic, &mut self.last_pal_pic);
            if !self.last_rgb_valid {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        // Frame buffer: in the mv<0 path a fresh buffer is allocated;
        // otherwise ff_reget_buffer reuses the last picture in place.
        let mut rgb = if mv_neg {
            vec![0u8; self.frame_size()]
        } else {
            let mut v = self.last_rgb.clone();
            v.resize(self.frame_size(), 0);
            v
        };

        let base = self.rgb_base();
        let stride = self.rgb_stride();
        let pal_stride = self.pal_stride as isize;
        let mask_stride = self.mask_stride as isize;

        if is_555 {
            let mut gb2 = ByteContext::new(buf, 0);
            decode_555(&mut gb2, &mut rgb, base, stride, keyframe, self.width, self.height)?;
            buf_size -= gb2.tell() as i32;
        } else {
            if keyframe {
                self.corrupted = false;
                self.sc[0].reset();
                if self.slice_split != 0 {
                    self.sc[1].reset();
                }
            }
            if is_rle {
                let mut gb = GetBitContext::init_get_bits(buf);
                decode_rle(
                    &mut gb,
                    &mut self.pal_pic,
                    pal_stride,
                    &mut rgb,
                    base,
                    stride,
                    &self.pal,
                    keyframe,
                    self.split_position,
                    0,
                    self.width,
                    self.height,
                )?;
                gb.align_get_bits();
                if self.slice_split != 0 {
                    decode_rle(
                        &mut gb,
                        &mut self.pal_pic,
                        pal_stride,
                        &mut rgb,
                        base,
                        stride,
                        &self.pal,
                        keyframe,
                        self.split_position,
                        1,
                        self.width,
                        self.height,
                    )?;
                }
                gb.align_get_bits();
                buf_size -= gb.get_bits_count() >> 3;
            } else if !implicit_rect || wmv9_mask != -1 {
                if self.corrupted {
                    return Err(AVERROR_INVALIDDATA);
                }
                let mut gb2 = ByteContext::new(buf, ARITH2_PADDING);
                let mut ac = Arith2::init(&mut gb2);
                self.keyframe = keyframe;

                let mut draw = Rect2 {
                    left: 0,
                    top: 0,
                    right: self.width,
                    bottom: self.height,
                };
                if wmv9_mask == -1 {
                    for i in 0..used_rects {
                        let r = Rect2 {
                            left: wmv9_rects[i].x,
                            top: wmv9_rects[i].y,
                            right: wmv9_rects[i].x + wmv9_rects[i].w,
                            bottom: wmv9_rects[i].y + wmv9_rects[i].h,
                        };
                        calc_draw_region(&mut draw, &r);
                    }
                }

                if draw.left >= self.width
                    || draw.right > self.width
                    || draw.top >= self.height
                    || draw.bottom > self.height
                {
                    return Err(AVERROR_INVALIDDATA);
                }

                if self.slice_split != 0 && draw.bottom - draw.top >= 10 {
                    self.split_position =
                        calc_split_position(self.split_position, &draw, self.height);
                    let r = {
                        let mut fc = Mss12Frame {
                            width: self.width,
                            height: self.height,
                            pal: &self.pal,
                            pal_stride,
                            mask_stride,
                            rgb_stride: stride,
                            rgb_base: base,
                            keyframe,
                            mv_x: self.mv_x,
                            mv_y: self.mv_y,
                            pal_pic: &mut self.pal_pic,
                            last_pal_pic: &self.last_pal_pic,
                            mask: &mut self.mask,
                            rgb_pic: &mut rgb,
                            last_rgb_pic: if mv_neg { Some(&self.last_rgb) } else { None },
                            depth: 0,
                        };
                        fc.decode_rect(
                            &mut self.sc[0],
                            &mut ac,
                            &mut gb2,
                            0,
                            draw.top,
                            self.width,
                            self.split_position - draw.top,
                        )
                    };
                    if r.is_err() {
                        self.corrupted = true;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let consumed = ac.get_consumed_bytes(&gb2);
                    buf_size -= consumed;
                    if self.slice_split != 0 {
                        // C checks only before initializing the second coder.
                        if buf_size < 1 {
                            return Err(AVERROR_INVALIDDATA);
                        }
                        buf = buf.get(consumed.max(0) as usize..).unwrap_or(&[]);
                        let mut gb2 = ByteContext::new(buf, ARITH2_PADDING);
                        let mut ac = Arith2::init(&mut gb2);
                        let r = {
                            let mut fc = Mss12Frame {
                                width: self.width,
                                height: self.height,
                                pal: &self.pal,
                                pal_stride,
                                mask_stride,
                                rgb_stride: stride,
                                rgb_base: base,
                                keyframe,
                                mv_x: self.mv_x,
                                mv_y: self.mv_y,
                                pal_pic: &mut self.pal_pic,
                                last_pal_pic: &self.last_pal_pic,
                                mask: &mut self.mask,
                                rgb_pic: &mut rgb,
                                last_rgb_pic: if mv_neg {
                                    Some(&self.last_rgb)
                                } else {
                                    None
                                },
                                depth: 0,
                            };
                            fc.decode_rect(
                                &mut self.sc[1],
                                &mut ac,
                                &mut gb2,
                                0,
                                self.split_position,
                                self.width,
                                draw.bottom - self.split_position,
                            )
                        };
                        if r.is_err() {
                            self.corrupted = true;
                            return Err(AVERROR_INVALIDDATA);
                        }
                        let consumed = ac.get_consumed_bytes(&gb2);
                        buf_size -= consumed;
                    }
                } else {
                    let r = {
                        let mut fc = Mss12Frame {
                            width: self.width,
                            height: self.height,
                            pal: &self.pal,
                            pal_stride,
                            mask_stride,
                            rgb_stride: stride,
                            rgb_base: base,
                            keyframe,
                            mv_x: self.mv_x,
                            mv_y: self.mv_y,
                            pal_pic: &mut self.pal_pic,
                            last_pal_pic: &self.last_pal_pic,
                            mask: &mut self.mask,
                            rgb_pic: &mut rgb,
                            last_rgb_pic: if mv_neg { Some(&self.last_rgb) } else { None },
                            depth: 0,
                        };
                        fc.decode_rect(
                            &mut self.sc[0],
                            &mut ac,
                            &mut gb2,
                            draw.left,
                            draw.top,
                            draw.right - draw.left,
                            draw.bottom - draw.top,
                        )
                    };
                    if r.is_err() {
                        self.corrupted = true;
                        return Err(AVERROR_INVALIDDATA);
                    }
                    let consumed = ac.get_consumed_bytes(&gb2);
                    buf_size -= consumed;
                }
            } else {
                self.pal_pic.fill(0);
            }
        }

        if has_wmv9 {
            for i in 0..used_rects {
                let r = wmv9_rects[i];
                if r.coded != 0 {
                    // Full VC-1 I-frame decoding is not reachable through the
                    // registered vc1 module API (see module docs).
                    return Err(AVERROR_PATCHWELCOME);
                }
                let mut dst = PlaneMut {
                    buf: &mut rgb,
                    base: base + r.y as isize * stride + r.x as isize * 3,
                    stride,
                    step: 3,
                };
                let mask = PlaneRef {
                    buf: &self.mask,
                    base: r.y as isize * mask_stride + r.x as isize,
                    stride: mask_stride,
                    step: 1,
                };
                if wmv9_mask != -1 {
                    mss2_gray_fill_masked(&mut dst, wmv9_mask, mask, r.w, r.h);
                } else {
                    for _ in 0..r.h {
                        for k in 0..r.w * 3 {
                            dst.set(k, 0, 0x80);
                        }
                        dst.base += stride;
                    }
                }
            }
        }

        let _ = buf_size;

        // Publish the frame: last_pic = frame, and hand a reference to the
        // caller (av_frame_ref semantics).
        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = fmt;
        frame.linesize[0] = self.linesize as i32;
        // AV_FRAME_FLAG_KEY = 1 << 1 (libavutil/frame.h, release/9.1).
        frame.flags = if keyframe { 1 << 1 } else { 0 };
        frame.buf[0] = Some(AVBuffer::from_bytes(&rgb));
        self.last_rgb = rgb;
        self.last_rgb_valid = true;
        self.last_pic_format = fmt;
        self.queue.push_back(frame);
        Ok(())
    }
}

impl Decoder for Mss2Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.init_mss12(par)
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
                self.flushed = false;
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
        self.last_rgb.clear();
        self.last_rgb_valid = false;
        self.last_pic_format = -1;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MSS2
    }

    fn name(&self) -> &'static str {
        "mss2"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log2_helpers() {
        assert_eq!(av_log2(0), 0);
        assert_eq!(av_log2(1), 0);
        assert_eq!(av_log2(2), 1);
        assert_eq!(av_log2(3), 1);
        assert_eq!(av_log2(256), 8);
        assert_eq!(av_log2(-1), 31);
        assert_eq!(av_ceil_log2(0), 0);
        assert_eq!(av_ceil_log2(1), 0);
        assert_eq!(av_ceil_log2(2), 1);
        assert_eq!(av_ceil_log2(3), 2);
        assert_eq!(av_ceil_log2(256), 8);
        assert_eq!(av_ceil_log2(257), 9);
    }

    #[test]
    fn arith2_bit_trace() {
        // value = 0x800000, range = 0x1000000: bit = (0x1000000 >= 0xFFFFFF) = 1,
        // low = 0x800000. Then range = 0x800000: (0x800000 >= 0xFFFFFF) = 0,
        // high = 0x800000 + 0x400000 - 1.
        let data = [0x80u8, 0x00, 0x00, 0x00, 0x00];
        let mut bc = ByteContext::new(&data, 0);
        let mut ac = Arith2::init(&mut bc);
        assert_eq!(ac.get_bit(&mut bc), 1);
        assert_eq!((ac.low, ac.high), (0x80_0000, 0xFF_FFFF));
        assert_eq!(ac.get_bit(&mut bc), 0);
        assert_eq!((ac.low, ac.high), (0x80_0000, 0xBF_FFFF));
        assert_eq!(ac.get_bit(&mut bc), 0);
        assert_eq!((ac.low, ac.high), (0x80_0000, 0x9F_FFFF));
    }

    #[test]
    fn pal_v2_decodes_free_entries() {
        let mut pal = [0u32; 256];
        let buf = [2u8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0xFF];
        assert_eq!(decode_pal_v2(&mut pal, 3, &buf), Ok(7));
        assert_eq!(pal[253], 0x0011_2233);
        assert_eq!(pal[254], 0x0044_5566);
        assert_eq!(pal[255], 0);
        assert_eq!(decode_pal_v2(&mut pal, 3, &buf[..6]), Err(AVERROR_INVALIDDATA));
        assert_eq!(decode_pal_v2(&mut pal, 1, &buf), Err(AVERROR_INVALIDDATA));
        assert_eq!(decode_pal_v2(&mut pal, 0, &[]), Ok(0));
    }

    #[test]
    fn decode_555_literal_and_copy_above() {
        // 2x2 RGB555, rows stored bottom-up (negative stride as in mss2.c).
        let linesize = 4usize;
        let mut buf = vec![0u8; linesize * 2];
        let base = linesize as isize;
        let stride = -(linesize as isize);
        // row 0: two literals; row 1: two copy-above markers (b == 128).
        let data = [0x01u8, 0x23, 0x01, 0x45, 0x80, 0x80];
        let mut bc = ByteContext::new(&data, 0);
        decode_555(&mut bc, &mut buf, base, stride, true, 2, 2).unwrap();
        let px = |b: &[u8], i: usize| u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
        assert_eq!(px(&buf[4..], 0), 0x0123);
        assert_eq!(px(&buf[4..], 1), 0x0145);
        assert_eq!(px(&buf[0..], 0), 0x0123);
        assert_eq!(px(&buf[0..], 1), 0x0145);
    }

    #[test]
    fn decode_555_repeat_run() {
        // 3x1: literal 0x0234, then repeat code b=131 with one extension
        // byte 1 -> repeat = (0 << 8) + 1 + 1 = 2 more pixels.
        let mut buf = vec![0u8; 6];
        let data = [0x02u8, 0x34, 0x83, 0x01];
        let mut bc = ByteContext::new(&data, 0);
        decode_555(&mut bc, &mut buf, 0, -6, true, 3, 1).unwrap();
        for i in 0..3 {
            assert_eq!(u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]), 0x0234);
        }
    }

    #[test]
    fn gray_fill_masked_honours_mask() {
        let mut dst = vec![0u8; 4 * 3 * 2];
        let mask = [0u8, 1, 0, 1, 1, 0, 1, 0];
        {
            let mut dv = PlaneMut { buf: &mut dst, base: 0, stride: 12, step: 3 };
            let mv = PlaneRef { buf: &mask, base: 0, stride: 4, step: 1 };
            mss2_gray_fill_masked(&mut dv, 1, mv, 4, 2);
        }
        for y in 0..2 {
            for x in 0..4 {
                let o = y * 12 + x * 3;
                let exp = if mask[y * 4 + x] == 1 { 0x80 } else { 0 };
                assert_eq!(&dst[o..o + 3], &[exp, exp, exp], "({x},{y})");
            }
        }
    }

    #[test]
    fn blit_wmv9_neutral_chroma() {
        let mut dst = vec![0u8; 2 * 3 * 2];
        let y = [128u8, 200, 128, 200];
        let u = [128u8, 128, 128];
        let v = [128u8, 128, 128];
        {
            let mut dv = PlaneMut { buf: &mut dst, base: 0, stride: 6, step: 3 };
            mss2_blit_wmv9(
                &mut dv,
                PlaneRef { buf: &y, base: 0, stride: 2, step: 1 },
                PlaneRef { buf: &u, base: 0, stride: 1, step: 1 },
                PlaneRef { buf: &v, base: 0, stride: 1, step: 1 },
                2,
                2,
            );
        }
        assert_eq!(&dst[0..3], &[128, 128, 128]);
        assert_eq!(&dst[3..6], &[200, 200, 200]);
        assert_eq!(&dst[6..9], &[128, 128, 128]);
        assert_eq!(&dst[9..12], &[200, 200, 200]);
    }

    #[test]
    fn blit_wmv9_masked_skips_non_matching() {
        let mut dst = vec![0xAAu8; 2 * 3];
        let y = [16u8, 16];
        let u = [128u8, 128];
        let v = [128u8, 128];
        let mask = [0u8, 1];
        {
            let mut dv = PlaneMut { buf: &mut dst, base: 0, stride: 6, step: 3 };
            mss2_blit_wmv9_masked(
                &mut dv,
                1,
                PlaneRef { buf: &mask, base: 0, stride: 2, step: 1 },
                PlaneRef { buf: &y, base: 0, stride: 2, step: 1 },
                PlaneRef { buf: &u, base: 0, stride: 1, step: 1 },
                PlaneRef { buf: &v, base: 0, stride: 1, step: 1 },
                2,
                1,
            );
        }
        // mask[0] != maskcolor -> untouched; mask[1] == 1 -> y=16 written.
        assert_eq!(&dst[0..3], &[0xAA, 0xAA, 0xAA]);
        assert_eq!(&dst[3..6], &[16, 16, 16]);
    }

    #[test]
    fn upsample_plane_even_dims() {
        let mut plane = vec![0u8; 4 * 2];
        plane[0] = 10;
        plane[1] = 20;
        upsample_plane(&mut plane, 4, 2, 2);
        assert_eq!(&plane[0..2], &[10, 10]);
        assert_eq!(&plane[4..6], &[10, 10]);
    }
}
