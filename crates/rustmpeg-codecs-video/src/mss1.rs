//! Microsoft Screen 1 decoder - port of mss1.c + mss12.c (release/9.1).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSS1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const THRESH_ADAPTIVE: i32 = -1;
const THRESH_LOW: i32 = 15;
const THRESH_HIGH: i32 = 50;
const MAX_OVERREAD: i32 = 16;

#[derive(Clone)]
struct Model {
    cum_prob: [i16; 257],
    weights: [i16; 257],
    idx2sym: [u8; 257],
    num_syms: i32,
    thr_weight: i32,
    threshold: i32,
}

impl Model {
    fn new() -> Self {
        Self { cum_prob: [0; 257], weights: [0; 257], idx2sym: [0; 257], num_syms: 0, thr_weight: 0, threshold: 0 }
    }
    fn init(&mut self, num_syms: i32, thr_weight: i32) {
        self.num_syms = num_syms;
        self.thr_weight = thr_weight;
        self.threshold = num_syms * thr_weight;
    }
    fn reset(&mut self) {
        for i in 0..=(self.num_syms as usize) {
            self.weights[i] = 1;
            self.cum_prob[i] = (self.num_syms - i as i32) as i16;
        }
        self.weights[0] = 0;
        for i in 0..self.num_syms as usize {
            self.idx2sym[i + 1] = i as u8;
        }
    }
    fn calc_threshold(&self) -> i32 {
        let mut thr = 2 * self.weights[self.num_syms as usize] as i32 - 1;
        thr = ((thr >> 1) + 4 * self.cum_prob[0] as i32) / thr;
        thr.min(0x3FFF)
    }
    fn rescale(&mut self) {
        if self.thr_weight == THRESH_ADAPTIVE {
            self.threshold = self.calc_threshold();
        }
        while self.cum_prob[0] as i32 > self.threshold {
            let mut cum = 0i32;
            for i in (0..=(self.num_syms as usize)).rev() {
                self.cum_prob[i] = cum as i16;
                self.weights[i] = ((self.weights[i] as i32 + 1) >> 1) as i16;
                cum += self.weights[i] as i32;
            }
        }
    }
    fn update(&mut self, mut val: i32) {
        if self.weights[val as usize] == self.weights[(val - 1) as usize] {
            let mut i = val;
            while self.weights[(i - 1) as usize] == self.weights[val as usize] {
                i -= 1;
            }
            if i != val {
                let s1 = self.idx2sym[val as usize];
                let s2 = self.idx2sym[i as usize];
                self.idx2sym[val as usize] = s2;
                self.idx2sym[i as usize] = s1;
                val = i;
            }
        }
        self.weights[val as usize] += 1;
        for i in (0..val).rev() {
            self.cum_prob[i as usize] += 1;
        }
        self.rescale();
    }
}

#[derive(Clone)]
struct PixContext {
    cache_size: usize,
    num_syms: i32,
    cache: [u8; 12],
    cache_model: Model,
    full_model: Model,
    sec_models: Vec<[Model; 4]>,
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
            sec_models: (0..15).map(|_| [Model::new(), Model::new(), Model::new(), Model::new()]).collect(),
            special_initial_cache: false,
        }
    }
    fn init(&mut self, cache_size: i32, full_syms: i32, special: bool) {
        self.cache_size = (cache_size + 4) as usize;
        self.num_syms = cache_size;
        self.special_initial_cache = special;
        self.cache_model.init(cache_size + 1, THRESH_LOW);
        self.full_model.init(full_syms, THRESH_HIGH);
        let sec_order = [1i32, 7, 6, 1];
        let mut idx = 0usize;
        for (i, &cnt) in sec_order.iter().enumerate() {
            for _ in 0..cnt {
                for k in 0..4 {
                    self.sec_models[idx][k].init(2 + i as i32, if i == 0 { THRESH_ADAPTIVE } else { THRESH_LOW });
                }
                idx += 1;
            }
        }
    }
    fn reset(&mut self) {
        if !self.special_initial_cache {
            for i in 0..self.cache_size {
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

struct Arith {
    low: i32,
    high: i32,
    value: i32,
    overread: i32,
}

impl Arith {
    fn normalise(&mut self, gb: &mut GetBitContext) {
        loop {
            if self.high >= 0x8000 {
                if self.low < 0x8000 {
                    if self.low >= 0x4000 && self.high < 0xC000 {
                        self.value -= 0x4000;
                        self.low -= 0x4000;
                        self.high -= 0x4000;
                    } else {
                        return;
                    }
                } else {
                    self.value -= 0x8000;
                    self.low -= 0x8000;
                    self.high -= 0x8000;
                }
            }
            self.value <<= 1;
            self.low <<= 1;
            self.high <<= 1;
            self.high |= 1;
            if gb.bits_left() < 1 {
                self.overread += 1;
            }
            self.value |= gb.get_bits(1) as i32;
        }
    }
    fn get_bit(&mut self, gb: &mut GetBitContext) -> i32 {
        let range = self.high - self.low + 1;
        let bit = if 2 * self.value - self.low >= self.high { 1 } else { 0 };
        if bit != 0 {
            self.low += range >> 1;
        } else {
            self.high = self.low + (range >> 1) - 1;
        }
        self.normalise(gb);
        bit
    }
    fn get_bits(&mut self, gb: &mut GetBitContext, bits: i32) -> i32 {
        let range = self.high - self.low + 1;
        let val = (((self.value - self.low + 1) << bits) - 1) / range;
        let prob = range * val;
        self.high = ((prob + range) >> bits) + self.low - 1;
        self.low += prob >> bits;
        self.normalise(gb);
        val
    }
    fn get_number(&mut self, gb: &mut GetBitContext, mod_val: i32) -> i32 {
        let range = self.high - self.low + 1;
        let val = ((self.value - self.low + 1) * mod_val - 1) / range;
        let prob = range * val;
        self.high = (prob + range) / mod_val + self.low - 1;
        self.low += prob / mod_val;
        self.normalise(gb);
        val
    }
    fn get_prob(&mut self, probs: &[i16; 257]) -> i32 {
        let range = self.high - self.low + 1;
        let val = ((self.value - self.low + 1) * probs[0] as i32 - 1) / range;
        let mut sym = 1usize;
        // C: while (probs[sym] > val) sym++;  An out-of-range val walks off
        // the array in C (UB); clamp to the last entry so malformed input
        // can never panic.
        loop {
            if sym >= probs.len() {
                sym = probs.len() - 1;
                break;
            }
            if probs[sym] as i32 <= val {
                break;
            }
            sym += 1;
        }
        self.high = range * probs[sym - 1] as i32 / probs[0] as i32 + self.low - 1;
        self.low += range * probs[sym] as i32 / probs[0] as i32;
        sym as i32
    }
    fn get_model_sym(&mut self, gb: &mut GetBitContext, m: &mut Model) -> i32 {
        let idx = self.get_prob(&m.cum_prob.clone());
        let val = m.idx2sym[idx as usize] as i32;
        m.update(idx);
        self.normalise(gb);
        val
    }
}

#[derive(Clone)]
struct SliceContext {
    intra_region: Model,
    inter_region: Model,
    pivot: Model,
    edge_mode: Model,
    split_mode: Model,
    intra_pix: PixContext,
    inter_pix: PixContext,
}

impl SliceContext {
    fn new() -> Self {
        Self {
            intra_region: Model::new(),
            inter_region: Model::new(),
            pivot: Model::new(),
            edge_mode: Model::new(),
            split_mode: Model::new(),
            intra_pix: PixContext::new(),
            inter_pix: PixContext::new(),
        }
    }
    fn init(&mut self, full_syms: i32) {
        self.intra_region.init(2, THRESH_ADAPTIVE);
        self.inter_region.init(2, THRESH_ADAPTIVE);
        self.split_mode.init(3, THRESH_HIGH);
        self.edge_mode.init(2, THRESH_HIGH);
        self.pivot.init(3, THRESH_LOW);
        self.intra_pix.init(8, full_syms, false);
        self.inter_pix.init(2, full_syms, false);
    }
    fn reset(&mut self) {
        self.intra_region.reset();
        self.inter_region.reset();
        self.split_mode.reset();
        self.edge_mode.reset();
        self.pivot.reset();
        self.intra_pix.reset();
        self.inter_pix.reset();
    }
}

pub struct Mss1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pic: Vec<u8>,
    mask: Vec<u8>,
    mask_stride: usize,
    depth: i32,
    pal: [u32; 256],
    free_colours: i32,
    keyframe: bool,
    corrupted: bool,
    sc: SliceContext,
}

impl Default for Mss1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pic: Vec::new(),
            mask: Vec::new(),
            mask_stride: 0,
            depth: 0,
            pal: [0; 256],
            free_colours: 0,
            keyframe: false,
            corrupted: true,
            sc: SliceContext::new(),
        }
    }
}

impl Mss1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_pixel(ac: &mut Arith, gb: &mut GetBitContext, pctx: &mut PixContext, ngb: &[u8], any_ngb: bool) -> Result<i32, i32> {
        if ac.overread > MAX_OVERREAD {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut val = ac.get_model_sym(gb, &mut pctx.cache_model);
        let pix: i32;
        if val < pctx.num_syms {
            if any_ngb {
                let mut idx = 0i32;
                let mut i = 0usize;
                while i < pctx.cache_size {
                    let mut j = 0usize;
                    while j < ngb.len() {
                        if pctx.cache[i] == ngb[j] {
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
                val = (i as i32).min(pctx.cache_size as i32 - 1);
            }
            pix = pctx.cache[val as usize] as i32;
        } else {
            pix = ac.get_model_sym(gb, &mut pctx.full_model);
            let mut i = 0usize;
            while i + 1 < pctx.cache_size {
                if pctx.cache[i] == pix as u8 {
                    break;
                }
                i += 1;
            }
            val = i as i32;
        }
        if val != 0 {
            let mut i = val as usize;
            while i > 0 {
                pctx.cache[i] = pctx.cache[i - 1];
                i -= 1;
            }
            pctx.cache[0] = pix as u8;
        }
        Ok(pix)
    }

    fn decode_pixel_ctx(ac: &mut Arith, gb: &mut GetBitContext, pctx: &mut PixContext, plane: &[u8], stride: usize, x: i32, y: i32, has_right: bool) -> Result<i32, i32> {
        let off = (y as usize) * stride + x as usize;
        let mut neighbours = [0u8; 4];
        if y == 0 {
            let v = if off == 0 { 0 } else { plane[off - 1] };
            neighbours = [v; 4];
        } else {
            neighbours[1] = plane[off - stride];
            if x == 0 {
                neighbours[0] = neighbours[1];
                neighbours[3] = neighbours[1];
            } else {
                neighbours[0] = plane[off - stride - 1];
                neighbours[3] = plane[off - 1];
            }
            if has_right {
                neighbours[2] = plane[off - stride + 1];
            } else {
                neighbours[2] = neighbours[1];
            }
        }
        let mut sub = 0i32;
        if x >= 2 && plane[off - 2] == neighbours[3] {
            sub = 1;
        }
        if y >= 2 && plane[off - 2 * stride] == neighbours[1] {
            sub |= 2;
        }
        let mut ref_pix = [0u8; 4];
        let mut nlen = 1usize;
        ref_pix[0] = neighbours[0];
        for i in 1..4 {
            let mut found = false;
            for j in 0..nlen {
                if ref_pix[j] == neighbours[i] {
                    found = true;
                    break;
                }
            }
            if !found {
                ref_pix[nlen] = neighbours[i];
                nlen += 1;
            }
        }
        let layer = match nlen {
            1 => 0,
            2 => {
                if neighbours[1] == neighbours[0] {
                    if neighbours[2] == neighbours[0] { 1 } else if neighbours[3] == neighbours[0] { 2 } else { 3 }
                } else if neighbours[2] == neighbours[0] {
                    if neighbours[3] == neighbours[0] { 4 } else { 5 }
                } else if neighbours[3] == neighbours[0] { 6 } else { 7 }
            }
            3 => {
                if neighbours[1] == neighbours[0] { 8 }
                else if neighbours[2] == neighbours[0] { 9 }
                else if neighbours[3] == neighbours[0] { 10 }
                else if neighbours[2] == neighbours[1] { 11 }
                else if neighbours[1] == neighbours[3] { 12 }
                else { 13 }
            }
            _ => 14,
        };
        let pix = ac.get_model_sym(gb, &mut pctx.sec_models[layer][sub as usize]);
        if (pix as usize) < nlen {
            Ok(ref_pix[pix as usize] as i32)
        } else {
            Self::decode_pixel(ac, gb, pctx, &ref_pix[..nlen], true)
        }
    }

}

impl Mss1Decoder {
    /// `decode_region` (mss12.c): decode `width` x `height` pixels at
    /// picture position (x, y) of `plane` (byte stride), using `pctx`.
    #[allow(clippy::too_many_arguments)]
    fn decode_region(
        ac: &mut Arith,
        gb: &mut GetBitContext,
        plane: &mut [u8],
        stride: usize,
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
                let p = if i == 0 && j == 0 {
                    Self::decode_pixel(ac, gb, pctx, &[], false)?
                } else {
                    Self::decode_pixel_in_context(
                        ac,
                        gb,
                        pctx,
                        plane,
                        stride,
                        ax,
                        ay,
                        i,
                        j,
                        width - i - 1 != 0,
                    )?
                };
                if p < 0 {
                    return Err(p);
                }
                if let Some(dst) = plane.get_mut(ay as usize * stride + ax as usize) {
                    *dst = p as u8;
                }
            }
        }
        Ok(())
    }

    /// `decode_pixel_in_context` (mss12.c). `ax`/`ay` are picture
    /// coordinates; `lx`/`ly` are coordinates local to the current region.
    #[allow(clippy::too_many_arguments)]
    fn decode_pixel_in_context(
        ac: &mut Arith,
        gb: &mut GetBitContext,
        pctx: &mut PixContext,
        plane: &[u8],
        stride: usize,
        ax: i32,
        ay: i32,
        lx: i32,
        ly: i32,
        has_right: bool,
    ) -> Result<i32, i32> {
        // Safe pixel fetch: C reads raw pointers; out-of-range addresses
        // never occur for valid geometry, malformed input reads 0 here.
        let get = |x: i32, y: i32| -> u8 {
            if x < 0 || y < 0 {
                0
            } else {
                plane
                    .get(y as usize * stride + x as usize)
                    .copied()
                    .unwrap_or(0)
            }
        };
        let mut neighbours = [0u8; 4]; // TL, T, TR, L
        if ly == 0 {
            neighbours = [get(ax - 1, ay); 4];
        } else {
            neighbours[1] = get(ax, ay - 1);
            if lx == 0 {
                neighbours[0] = neighbours[1];
                neighbours[3] = neighbours[1];
            } else {
                neighbours[0] = get(ax - 1, ay - 1);
                neighbours[3] = get(ax - 1, ay);
            }
            neighbours[2] = if has_right {
                get(ax + 1, ay - 1)
            } else {
                neighbours[1]
            };
        }
        let mut sub = 0usize;
        if lx >= 2 && get(ax - 2, ay) == neighbours[3] {
            sub = 1;
        }
        if ly >= 2 && get(ax, ay - 2) == neighbours[1] {
            sub |= 2;
        }
        let mut ref_pix = [0u8; 4];
        let mut nlen = 1usize;
        ref_pix[0] = neighbours[0];
        for i in 1..4 {
            let mut found = false;
            for j in 0..nlen {
                if ref_pix[j] == neighbours[i] {
                    found = true;
                    break;
                }
            }
            if !found {
                ref_pix[nlen] = neighbours[i];
                nlen += 1;
            }
        }
        let layer = match nlen {
            1 => 0,
            2 => {
                if neighbours[1] == neighbours[0] {
                    if neighbours[2] == neighbours[0] { 1 } else if neighbours[3] == neighbours[0] { 2 } else { 3 }
                } else if neighbours[2] == neighbours[0] {
                    if neighbours[3] == neighbours[0] { 4 } else { 5 }
                } else if neighbours[3] == neighbours[0] { 6 } else { 7 }
            }
            3 => {
                if neighbours[1] == neighbours[0] { 8 }
                else if neighbours[2] == neighbours[0] { 9 }
                else if neighbours[3] == neighbours[0] { 10 }
                else if neighbours[2] == neighbours[1] { 11 }
                else if neighbours[1] == neighbours[3] { 12 }
                else { 13 }
            }
            _ => 14,
        };
        let pix = ac.get_model_sym(gb, &mut pctx.sec_models[layer][sub]);
        if (pix as usize) < nlen {
            Ok(ref_pix[pix as usize] as i32)
        } else {
            Self::decode_pixel(ac, gb, pctx, &ref_pix[..nlen], true)
        }
    }

    fn decode_pivot(&mut self, ac: &mut Arith, gb: &mut GetBitContext, base: i32) -> Result<i32, i32> {
        let inv = ac.get_model_sym(gb, &mut self.sc.edge_mode);
        let mut val = ac.get_model_sym(gb, &mut self.sc.pivot) + 1;
        if val > 2 {
            if (base + 1) / 2 - 2 <= 0 {
                return Err(-1);
            }
            val = ac.get_number(gb, (base + 1) / 2 - 2) + 3;
        }
        if (val as u32) >= base as u32 {
            return Err(-1);
        }
        Ok(if inv != 0 { base - val } else { val })
    }

    fn decode_region_intra(&mut self, ac: &mut Arith, gb: &mut GetBitContext, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut self.sc.intra_region);
        let stride = self.width as usize;
        if mode == 0 {
            let pix = Self::decode_pixel(ac, gb, &mut self.sc.intra_pix, &[], false)?;
            if pix < 0 {
                return Err(pix);
            }
            for j in 0..height as usize {
                let off = ((y as usize) + j) * stride + x as usize;
                if off + width as usize <= self.pic.len() {
                    self.pic[off..off + width as usize].fill(pix as u8);
                }
            }
            Ok(())
        } else {
            Self::decode_region(
                ac,
                gb,
                &mut self.pic,
                stride,
                x,
                y,
                width,
                height,
                &mut self.sc.intra_pix,
            )
        }
    }

    /// `copy_rectangles` (mss12.c): only does anything when `last_rgb_pic`
    /// is set. MSS1 is PAL8-only and never sets rgb_pic/last_rgb_pic, so this
    /// is a no-op - exactly like upstream.
    fn copy_rectangles(&mut self, _x: i32, _y: i32, _width: i32, _height: i32) {}

    /// `motion_compensation` (mss12.c): returns -1 when `!c->rgb_pic`,
    /// which is always the case for MSS1.
    fn motion_compensation(&mut self, _x: i32, _y: i32, _width: i32, _height: i32) -> Result<(), i32> {
        Err(-1)
    }

    /// `decode_region_masked` (mss12.c) for the MSS1 (PAL8) case.
    fn decode_region_masked(&mut self, ac: &mut Arith, gb: &mut GetBitContext, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        let mask_stride = self.mask_stride;
        let stride = self.width as usize;
        for j in 0..height {
            for i in 0..width {
                let ax = x + i;
                let ay = y + j;
                let mask = self
                    .mask
                    .get(ay as usize * mask_stride + ax as usize)
                    .copied()
                    .unwrap_or(0);
                if mask == 0x02 {
                    self.copy_rectangles(ax, ay, 1, 1);
                } else if mask == 0x04 {
                    self.motion_compensation(ax, ay, 1, 1)?;
                } else if mask != 0x80 {
                    let p = if i == 0 && j == 0 {
                        Self::decode_pixel(ac, gb, &mut self.sc.intra_pix, &[], false)?
                    } else {
                        Self::decode_pixel_in_context(
                            ac,
                            gb,
                            &mut self.sc.intra_pix,
                            &self.pic,
                            stride,
                            ax,
                            ay,
                            i,
                            j,
                            width - i - 1 != 0,
                        )?
                    };
                    if p < 0 {
                        return Err(p);
                    }
                    if let Some(dst) = self.pic.get_mut(ay as usize * stride + ax as usize) {
                        *dst = p as u8;
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_region_inter(&mut self, ac: &mut Arith, gb: &mut GetBitContext, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut self.sc.inter_region);
        if mode == 0 {
            let mode = Self::decode_pixel(ac, gb, &mut self.sc.inter_pix, &[], false)?;
            if mode < 0 {
                return Err(mode);
            }
            match mode {
                0x02 => self.copy_rectangles(x, y, width, height),
                0x04 => return self.motion_compensation(x, y, width, height),
                0x80 => {}
                _ => return self.decode_region_intra(ac, gb, x, y, width, height),
            }
        } else {
            let mask_stride = self.mask_stride;
            let mut mask = std::mem::take(&mut self.mask);
            let r = Self::decode_region(
                ac,
                gb,
                &mut mask,
                mask_stride,
                x,
                y,
                width,
                height,
                &mut self.sc.inter_pix,
            );
            self.mask = mask;
            if r.is_err() {
                return Err(-1);
            }
            return self.decode_region_masked(ac, gb, x, y, width, height);
        }
        Ok(())
    }

    fn decode_rect(&mut self, ac: &mut Arith, gb: &mut GetBitContext, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        if ac.overread > MAX_OVERREAD {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.depth > 1024 {
            // Upstream recurses without a bound; cap to stay stack-safe.
            return Err(AVERROR_INVALIDDATA);
        }
        self.depth += 1;
        let r = self.decode_rect_inner(ac, gb, x, y, width, height);
        self.depth -= 1;
        r
    }

    fn decode_rect_inner(&mut self, ac: &mut Arith, gb: &mut GetBitContext, x: i32, y: i32, width: i32, height: i32) -> Result<(), i32> {
        let mode = ac.get_model_sym(gb, &mut self.sc.split_mode);
        match mode {
            0 => {
                let pivot = self.decode_pivot(ac, gb, height)?;
                if pivot < 1 {
                    return Err(-1);
                }
                self.decode_rect(ac, gb, x, y, width, pivot)?;
                self.decode_rect(ac, gb, x, y + pivot, width, height - pivot)
            }
            1 => {
                let pivot = self.decode_pivot(ac, gb, width)?;
                if pivot < 1 {
                    return Err(-1);
                }
                self.decode_rect(ac, gb, x, y, pivot, height)?;
                self.decode_rect(ac, gb, x + pivot, y, width - pivot, height)
            }
            2 => {
                if self.keyframe {
                    self.decode_region_intra(ac, gb, x, y, width, height)
                } else {
                    self.decode_region_inter(ac, gb, x, y, width, height)
                }
            }
            _ => Err(-1),
        }
    }
}

impl Decoder for Mss1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let ed = &par.extradata;
        if ed.len() < 52 + 256 * 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let total = u32::from_be_bytes(ed[0..4].try_into().unwrap());
        if (total as usize) < ed.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        if self.width <= 0 || self.height <= 0 || self.width > 4096 || self.height > 4096 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.free_colours = u32::from_be_bytes(ed[48..52].try_into().unwrap()) as i32;
        if (self.free_colours as u32) > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        for i in 0..256 {
            let o = 52 + i * 3;
            self.pal[i] = 0xFF00_0000 | ((ed[o] as u32) << 16) | ((ed[o + 1] as u32) << 8) | ed[o + 2] as u32;
        }
        self.sc.init(256);
        self.pic = vec![0u8; (self.width * self.height) as usize];
        // mss12.c: mask_stride = FFALIGN(width, 16).
        self.mask_stride = ((self.width as usize) + 15) & !15;
        self.mask = vec![0u8; self.mask_stride * self.height as usize];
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
                let data = pkt.data();
                let mut gb = GetBitContext::init_get_bits(data);
                let mut ac = Arith { low: 0, high: 0xFFFF, value: gb.get_bits(16) as i32, overread: 0 };
                self.keyframe = ac.get_bit(&mut gb) == 0;
                if self.keyframe {
                    self.corrupted = false;
                    self.sc.reset();
                    // decode_pal
                    if self.free_colours != 0 {
                        let ncol = ac.get_number(&mut gb, self.free_colours + 1);
                        for i in 0..ncol {
                            let r = ac.get_bits(&mut gb, 8);
                            let g = ac.get_bits(&mut gb, 8);
                            let b = ac.get_bits(&mut gb, 8);
                            let idx = (256 - self.free_colours + i) as usize;
                            if idx < 256 {
                                self.pal[idx] = 0xFF00_0000 | ((r as u32) << 16) | ((g as u32) << 8) | b as u32;
                            }
                        }
                    }
                } else if self.corrupted {
                    return Err(AVERROR_INVALIDDATA);
                }
                let r = self.decode_rect(&mut ac, &mut gb, 0, 0, self.width, self.height);
                self.corrupted = r.is_err();
                r?;
                let mut pal = vec![0u8; 1024];
                for (i, v) in self.pal.iter().enumerate() {
                    pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                // Upstream decodes into the picture bottom-up
                // (pal_pic = data + linesize*(height-1), negative stride) and
                // hands that buffer out unchanged. Mirror it so the frame
                // bytes match the oracle exactly.
                let mut out = vec![0u8; (self.width * self.height) as usize];
                let row = self.width as usize;
                for r in 0..self.height as usize {
                    let src = (self.height as usize - 1 - r) * row;
                    out[r * row..(r + 1) * row].copy_from_slice(&self.pic[src..src + row]);
                }
                let mut frame = AVFrame::new();
                frame.width = self.width;
                frame.height = self.height;
                frame.format = 11;
                frame.buf[0] = Some(AVBuffer::from_bytes(&out));
                frame.buf[1] = Some(AVBuffer::from_bytes(&pal));
                frame.linesize[0] = self.width;
                frame.linesize[1] = 1024;
                self.queue.push_back(frame);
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
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MSS1
    }
    fn name(&self) -> &'static str {
        "mss1"
    }
}
