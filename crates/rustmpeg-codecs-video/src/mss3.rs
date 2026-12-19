//! Microsoft Screen 3 / MS ATC Screen decoder - port of
//! `libavcodec/mss3.c` (MSA1) plus the two `libavcodec/mss34dsp.c`
//! helpers it uses (`ff_mss34_gen_quant_mat`, `ff_mss34_dct_put`).
//!
//! The arithmetic coder, the adaptive models and every block decoder are
//! literal ports. 32-bit unsigned arithmetic that wraps in C uses
//! `wrapping_*` here; the DCT is FFmpeg's integer Loeffler transform with
//! the exact unsigned intermediates of the C macro.

use crate::jpeg_tables::{STD_CHR_Q, STD_LUM_Q, ZIGZAG};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MSA1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::Decoder;
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

const HEADER_SIZE: usize = 27;

const MODEL2_SCALE: u32 = 13;
const MODEL_SCALE: u32 = 15;
const MODEL256_SEC_SCALE: u32 = 9;

const RAC_BOTTOM: u32 = 0x0100_0000;

#[derive(Clone, Copy)]
struct Model2 {
    upd_val: i32,
    till_rescale: i32,
    zero_freq: u32,
    zero_weight: u32,
    total_freq: u32,
    total_weight: u32,
}

impl Model2 {
    fn new() -> Self {
        let mut m = Self {
            upd_val: 0,
            till_rescale: 0,
            zero_freq: 0,
            zero_weight: 0,
            total_freq: 0,
            total_weight: 0,
        };
        m.reset();
        m
    }

    /// `model2_reset`.
    fn reset(&mut self) {
        self.zero_weight = 1;
        self.total_weight = 2;
        self.zero_freq = 0x1000;
        self.total_freq = 0x2000;
        self.upd_val = 4;
        self.till_rescale = 4;
    }

    /// `model2_update`.
    fn update(&mut self, bit: i32) {
        if bit == 0 {
            self.zero_weight = self.zero_weight.wrapping_add(1);
        }
        self.till_rescale -= 1;
        if self.till_rescale != 0 {
            return;
        }
        self.total_weight = self.total_weight.wrapping_add(self.upd_val as u32);
        if self.total_weight > 0x2000 {
            self.total_weight = (self.total_weight + 1) >> 1;
            self.zero_weight = (self.zero_weight + 1) >> 1;
            if self.total_weight == self.zero_weight {
                self.total_weight = self.zero_weight + 1;
            }
        }
        self.upd_val = self.upd_val * 5 >> 2;
        if self.upd_val > 64 {
            self.upd_val = 64;
        }
        let scale = 0x8000_0000u32 / self.total_weight;
        self.zero_freq = self.zero_weight.wrapping_mul(scale) >> 18;
        self.total_freq = self.total_weight.wrapping_mul(scale) >> 18;
        self.till_rescale = self.upd_val;
    }
}

#[derive(Clone, Copy)]
struct Model {
    weights: [i32; 16],
    freqs: [i32; 16],
    num_syms: i32,
    tot_weight: i32,
    upd_val: i32,
    max_upd_val: i32,
    till_rescale: i32,
}

impl Model {
    fn new(num_syms: i32) -> Self {
        let mut m = Self {
            weights: [0; 16],
            freqs: [0; 16],
            num_syms,
            tot_weight: 0,
            upd_val: 0,
            max_upd_val: 8 * num_syms + 48,
            till_rescale: 0,
        };
        m.reset();
        m
    }

    /// `model_reset`.
    fn reset(&mut self) {
        self.tot_weight = 0;
        for i in 0..(self.num_syms - 1) as usize {
            self.weights[i] = 1;
        }
        self.weights[(self.num_syms - 1) as usize] = 0;
        self.upd_val = self.num_syms;
        self.till_rescale = 1;
        self.update((self.num_syms - 1) as usize);
        self.upd_val = (self.num_syms + 6) >> 1;
        self.till_rescale = self.upd_val;
    }

    /// `model_update`.
    fn update(&mut self, val: usize) {
        let mut sum = 0i32;
        self.weights[val] += 1;
        self.till_rescale -= 1;
        if self.till_rescale != 0 {
            return;
        }
        self.tot_weight += self.upd_val;
        if self.tot_weight > 0x8000 {
            self.tot_weight = 0;
            for i in 0..self.num_syms as usize {
                self.weights[i] = (self.weights[i] + 1) >> 1;
                self.tot_weight += self.weights[i];
            }
        }
        let scale = if self.tot_weight != 0 {
            0x8000_0000u32 / self.tot_weight as u32
        } else {
            0
        };
        for i in 0..self.num_syms as usize {
            self.freqs[i] = ((sum as u32).wrapping_mul(scale) >> 16) as i32;
            sum += self.weights[i];
        }
        self.upd_val = self.upd_val * 5 >> 2;
        if self.upd_val > self.max_upd_val {
            self.upd_val = self.max_upd_val;
        }
        self.till_rescale = self.upd_val;
    }
}

#[derive(Clone)]
struct Model256 {
    weights: [i32; 256],
    freqs: [i32; 256],
    tot_weight: i32,
    secondary: [i32; 68],
    sec_size: i32,
    upd_val: i32,
    max_upd_val: i32,
    till_rescale: i32,
}

impl Model256 {
    fn new() -> Self {
        let mut m = Self {
            weights: [0; 256],
            freqs: [0; 256],
            tot_weight: 0,
            secondary: [0; 68],
            sec_size: (1 << 6) + 2,
            upd_val: 0,
            max_upd_val: 8 * 256 + 48,
            till_rescale: 0,
        };
        m.reset();
        m
    }

    /// `model256_reset`.
    fn reset(&mut self) {
        for i in 0..255 {
            self.weights[i] = 1;
        }
        self.weights[255] = 0;
        self.tot_weight = 0;
        self.upd_val = 256;
        self.till_rescale = 1;
        self.update(255);
        self.upd_val = (256 + 6) >> 1;
        self.till_rescale = self.upd_val;
    }

    /// `model256_update`.
    fn update(&mut self, val: usize) {
        let mut sum = 0i32;
        let mut sidx = 1usize;
        self.weights[val] += 1;
        self.till_rescale -= 1;
        if self.till_rescale != 0 {
            return;
        }
        self.tot_weight += self.upd_val;
        if self.tot_weight > 0x8000 {
            self.tot_weight = 0;
            for i in 0..256 {
                self.weights[i] = (self.weights[i] + 1) >> 1;
                self.tot_weight += self.weights[i];
            }
        }
        let scale = if self.tot_weight != 0 {
            0x8000_0000u32 / self.tot_weight as u32
        } else {
            0
        };
        self.secondary[0] = 0;
        for i in 0..256 {
            self.freqs[i] = ((sum as u32).wrapping_mul(scale) >> 16) as i32;
            sum += self.weights[i];
            let send = (self.freqs[i] >> MODEL256_SEC_SCALE) as usize;
            while sidx <= send {
                self.secondary[sidx] = i as i32 - 1;
                sidx += 1;
            }
        }
        while sidx < self.sec_size as usize {
            self.secondary[sidx] = 255;
            sidx += 1;
        }
        self.upd_val = self.upd_val * 5 >> 2;
        if self.upd_val > self.max_upd_val {
            self.upd_val = self.max_upd_val;
        }
        self.till_rescale = self.upd_val;
    }
}

struct RangeCoder {
    src: Vec<u8>,
    pos: usize,
    range: u32,
    low: u32,
    got_error: bool,
}

impl RangeCoder {
    fn new() -> Self {
        Self {
            src: Vec::new(),
            pos: 0,
            range: 0,
            low: 0,
            got_error: false,
        }
    }

    /// `rac_init`.
    fn init(&mut self, data: &[u8]) {
        self.src.clear();
        self.src.extend_from_slice(data);
        self.pos = 0;
        self.low = 0;
        for _ in 0..data.len().min(4) {
            self.low = (self.low << 8) | self.src[self.pos] as u32;
            self.pos += 1;
        }
        self.range = 0xFFFF_FFFF;
        self.got_error = false;
    }

    /// `rac_normalise`.
    fn normalise(&mut self) {
        loop {
            self.range <<= 8;
            self.low <<= 8;
            if self.pos < self.src.len() {
                self.low |= self.src[self.pos] as u32;
                self.pos += 1;
            } else if self.low == 0 {
                self.got_error = true;
                self.low = 1;
            }
            if self.low > self.range {
                self.got_error = true;
                self.low = 1;
            }
            if self.range >= RAC_BOTTOM {
                return;
            }
        }
    }

    /// `rac_get_bit`.
    fn get_bit(&mut self) -> i32 {
        self.range >>= 1;
        let bit = (self.range <= self.low) as i32;
        if bit != 0 {
            self.low = self.low.wrapping_sub(self.range);
        }
        if self.range < RAC_BOTTOM {
            self.normalise();
        }
        bit
    }

    /// `rac_get_bits`.
    fn get_bits(&mut self, nbits: i32) -> i32 {
        self.range >>= nbits;
        if self.range == 0 {
            // C divides by zero here; malformed input only.
            self.got_error = true;
            return 0;
        }
        let val = self.low / self.range;
        self.low = self.low.wrapping_sub(self.range.wrapping_mul(val));
        if self.range < RAC_BOTTOM {
            self.normalise();
        }
        val as i32
    }

    /// `rac_get_model2_sym`.
    fn get_model2_sym(&mut self, m: &mut Model2) -> i32 {
        let helper = m.zero_freq.wrapping_mul(self.range >> MODEL2_SCALE);
        let bit = (self.low >= helper) as i32;
        if bit != 0 {
            self.low = self.low.wrapping_sub(helper);
            self.range = self.range.wrapping_sub(helper);
        } else {
            self.range = helper;
        }
        if self.range < RAC_BOTTOM {
            self.normalise();
        }
        m.update(bit);
        bit
    }

    /// `rac_get_model_sym`.
    fn get_model_sym(&mut self, m: &mut Model) -> i32 {
        let mut val = 0i32;
        let mut prob = 0u32;
        let mut prob2 = self.range;
        self.range >>= MODEL_SCALE;
        let mut end = (m.num_syms >> 1) as usize;
        let mut end2 = m.num_syms as usize;
        loop {
            let helper = (m.freqs[end] as u32).wrapping_mul(self.range);
            if helper <= self.low {
                val = end as i32;
                prob = helper;
            } else {
                end2 = end;
                prob2 = helper;
            }
            end = (end2 + val as usize) >> 1;
            if end == val as usize {
                break;
            }
        }
        self.low = self.low.wrapping_sub(prob);
        self.range = prob2.wrapping_sub(prob);
        if self.range < RAC_BOTTOM {
            self.normalise();
        }
        m.update(val as usize);
        val
    }

    /// `rac_get_model256_sym`.
    fn get_model256_sym(&mut self, m: &mut Model256) -> i32 {
        let mut prob2 = self.range;
        self.range >>= MODEL_SCALE;
        let helper = if self.range != 0 { self.low / self.range } else { 0 };
        let mut ssym = (helper >> MODEL256_SEC_SCALE) as usize;
        let mut val = m.secondary[ssym];
        let mut end = m.secondary[ssym + 1] + 1;
        let mut start = end;
        while end > val + 1 {
            ssym = ((end + val) >> 1) as usize;
            if (m.freqs[ssym] as u32) <= helper {
                end = start;
                val = ssym as i32;
            } else {
                end = (end + val) >> 1;
                start = ssym as i32;
            }
        }
        let prob = (m.freqs[val as usize] as u32).wrapping_mul(self.range);
        if val != 255 {
            prob2 = (m.freqs[val as usize + 1] as u32).wrapping_mul(self.range);
        }
        self.low = self.low.wrapping_sub(prob);
        self.range = prob2.wrapping_sub(prob);
        if self.range < RAC_BOTTOM {
            self.normalise();
        }
        m.update(val as usize);
        val
    }
}

const FILL_BLOCK: i32 = 0;
const IMAGE_BLOCK: i32 = 1;
const DCT_BLOCK: i32 = 2;
const HAAR_BLOCK: i32 = 3;
const SKIP_BLOCK: i32 = 4;

struct BlockTypeContext {
    last_type: i32,
    bt_model: [Model; 5],
}

impl BlockTypeContext {
    fn new() -> Self {
        Self {
            last_type: SKIP_BLOCK,
            bt_model: std::array::from_fn(|_| Model::new(5)),
        }
    }
}

struct FillBlockCoder {
    fill_val: i32,
    coef_model: Model,
}

impl FillBlockCoder {
    fn new() -> Self {
        Self {
            fill_val: 0,
            coef_model: Model::new(12),
        }
    }
}

struct ImageBlockCoder {
    esc_model: Model256,
    vec_entry_model: Model256,
    vec_size_model: Model,
    vq_model: [Model; 125],
}

impl ImageBlockCoder {
    fn new() -> Self {
        Self {
            esc_model: Model256::new(),
            vec_entry_model: Model256::new(),
            vec_size_model: Model::new(3),
            vq_model: std::array::from_fn(|_| Model::new(5)),
        }
    }
}

struct DctBlockCoder {
    prev_dc: Vec<i32>,
    prev_dc_stride: i32,
    prev_dc_height: i32,
    quality: i32,
    qmat: [u16; 64],
    dc_model: Model,
    sign_model: Model2,
    ac_model: Model256,
}

impl DctBlockCoder {
    fn new(width: i32, height: i32, chroma: bool) -> Self {
        let shift = 2 + i32::from(chroma);
        let b_width = (width >> shift).max(0);
        let b_height = (height >> shift).max(0);
        Self {
            prev_dc: vec![0i32; (b_width * b_height) as usize],
            prev_dc_stride: b_width,
            prev_dc_height: b_height,
            quality: 0,
            qmat: [0; 64],
            dc_model: Model::new(12),
            sign_model: Model2::new(),
            ac_model: Model256::new(),
        }
    }
}

struct HaarBlockCoder {
    quality: i32,
    scale: i32,
    coef_model: Model256,
    coef_hi_model: Model,
}

impl HaarBlockCoder {
    fn new() -> Self {
        Self {
            quality: 0,
            scale: 0,
            coef_model: Model256::new(),
            coef_hi_model: Model::new(12),
        }
    }
}

// ---------------------------------------------------------------- blocks

/// `decode_block_type`.
fn decode_block_type(c: &mut RangeCoder, bt: &mut BlockTypeContext) -> i32 {
    let idx = bt.last_type.clamp(0, 4) as usize;
    bt.last_type = c.get_model_sym(&mut bt.bt_model[idx]);
    bt.last_type
}

/// `decode_coeff`.
fn decode_coeff(c: &mut RangeCoder, m: &mut Model) -> i32 {
    let mut val = c.get_model_sym(m);
    if val != 0 {
        let sign = c.get_bit();
        if val > 1 {
            val -= 1;
            val = (1 << val) + c.get_bits(val);
        }
        if sign == 0 {
            val = -val;
        }
    }
    val
}

/// `decode_fill_block`.
fn decode_fill_block(
    c: &mut RangeCoder,
    fc: &mut FillBlockCoder,
    dst: &mut [u8],
    stride: usize,
    block_size: usize,
) {
    fc.fill_val += decode_coeff(c, &mut fc.coef_model);
    let v = fc.fill_val as u8;
    for i in 0..block_size {
        let row = i * stride;
        dst[row..row + block_size].fill(v);
    }
}

/// `decode_image_block`.
fn decode_image_block(
    c: &mut RangeCoder,
    ic: &mut ImageBlockCoder,
    dst: &mut [u8],
    stride: usize,
    block_size: usize,
) {
    let mut vec = [0i32; 4];
    let vec_size = (c.get_model_sym(&mut ic.vec_size_model) + 2).clamp(0, 4) as usize;
    for v in vec.iter_mut().take(vec_size) {
        *v = c.get_model256_sym(&mut ic.vec_entry_model);
    }
    let mut prev_line = [0i32; 16];

    for j in 0..block_size {
        let mut a = 0i32;
        let mut b = 0i32;
        for i in 0..block_size {
            let cc = b;
            b = prev_line[i];
            let idx = (a + b * 5 + cc * 25).clamp(0, 124) as usize;
            a = c.get_model_sym(&mut ic.vq_model[idx]);
            prev_line[i] = a;
            let px = if a < 4 {
                vec[a as usize] as u8
            } else {
                c.get_model256_sym(&mut ic.esc_model) as u8
            };
            dst[j * stride + i] = px;
        }
    }
}

/// `decode_dct`.
fn decode_dct(
    c: &mut RangeCoder,
    bc: &mut DctBlockCoder,
    block: &mut [i32; 64],
    bx: i32,
    by: i32,
) -> i32 {
    let mut pos = 1usize;
    let blk_pos = bx + by * bc.prev_dc_stride;

    *block = [0i32; 64];

    let mut dc = decode_coeff(c, &mut bc.dc_model);
    if by != 0 {
        if bx != 0 {
            let l = bc.prev_dc[(blk_pos - 1) as usize];
            let tl = bc.prev_dc[(blk_pos - 1 - bc.prev_dc_stride) as usize];
            let t = bc.prev_dc[(blk_pos - bc.prev_dc_stride) as usize];
            if (t - tl).abs() <= (l - tl).abs() {
                dc += l;
            } else {
                dc += t;
            }
        } else {
            dc += bc.prev_dc[(blk_pos - bc.prev_dc_stride) as usize];
        }
    } else if bx != 0 {
        dc += bc.prev_dc[(bx - 1) as usize];
    }
    bc.prev_dc[blk_pos as usize] = dc;
    block[0] = dc * bc.qmat[0] as i32;

    while pos < 64 {
        let val = c.get_model256_sym(&mut bc.ac_model);
        if val == 0 {
            return 0;
        }
        if val == 0xF0 {
            pos += 16;
            continue;
        }
        let skip = val >> 4;
        let mut val = val & 0xF;
        if val == 0 {
            return -1;
        }
        pos += skip as usize;
        if pos >= 64 {
            return -1;
        }

        let sign = c.get_model2_sym(&mut bc.sign_model);
        if val > 1 {
            val -= 1;
            val = (1 << val) + c.get_bits(val);
        }
        if sign == 0 {
            val = -val;
        }

        let zz_pos = ZIGZAG[pos];
        block[zz_pos] = val * bc.qmat[zz_pos] as i32;
        pos += 1;
    }

    if pos == 64 { 0 } else { -1 }
}

/// `decode_dct_block`.
fn decode_dct_block(
    c: &mut RangeCoder,
    bc: &mut DctBlockCoder,
    dst: &mut [u8],
    stride: usize,
    block_size: usize,
    block: &mut [i32; 64],
    mb_x: i32,
    mb_y: i32,
) {
    let nblocks = block_size >> 3;
    let bx = mb_x * nblocks as i32;
    let by = mb_y * nblocks as i32;
    for j in 0..nblocks {
        for i in 0..nblocks {
            if decode_dct(c, bc, block, bx + i as i32, by + j as i32) != 0 {
                c.got_error = true;
                return;
            }
            let off = j * 8 * stride + i * 8;
            mss34_dct_put(&mut dst[off..], stride, block);
        }
    }
}

/// `decode_haar_block`.
fn decode_haar_block(
    c: &mut RangeCoder,
    hc: &mut HaarBlockCoder,
    dst: &mut [u8],
    stride: usize,
    block_size: usize,
    block: &mut [i32; 256],
) {
    let hsize = block_size >> 1;

    for j in 0..block_size {
        for i in 0..block_size {
            let v = if i < hsize && j < hsize {
                c.get_model256_sym(&mut hc.coef_model)
            } else {
                decode_coeff(c, &mut hc.coef_hi_model)
            };
            block[j * block_size + i] = v * hc.scale;
        }
    }

    for j in 0..hsize {
        for i in 0..hsize {
            let base = j * block_size + i;
            let a = block[base];
            let b = block[base + hsize];
            let cc = block[base + hsize * block_size];
            let d = block[base + hsize * block_size + hsize];

            let t1 = a - b;
            let t2 = cc - d;
            let t3 = a + b;
            let t4 = cc + d;
            let row = j * 2 * stride + i * 2;
            dst[row] = clip_uint8(t1 - t2);
            dst[row + stride] = clip_uint8(t1 + t2);
            dst[row + 1] = clip_uint8(t3 - t4);
            dst[row + 1 + stride] = clip_uint8(t3 + t4);
        }
    }
}

/// `av_clip_uint8`.
fn clip_uint8(a: i32) -> u8 {
    if a & !0xFF != 0 {
        if a < 0 { 0 } else { 255 }
    } else {
        a as u8
    }
}

// ------------------------------------------------------- mss34dsp helpers

/// `ff_mss34_gen_quant_mat`.
fn mss34_gen_quant_mat(qmat: &mut [u16; 64], quality: i32, luma: bool) {
    let qsrc = if luma { &STD_LUM_Q } else { &STD_CHR_Q };
    if quality >= 50 {
        let scale = 200 - 2 * quality;
        for i in 0..64 {
            qmat[i] = ((qsrc[i] as i32 * scale + 50) / 100) as u16;
        }
    } else {
        for i in 0..64 {
            qmat[i] = ((5000 * qsrc[i] as i32 / quality + 50) / 100) as u16;
        }
    }
}

/// One pass of the `DCT_TEMPLATE` macro: `blk[off + k*step]`.
fn dct_template(blk: &mut [i32; 64], off: usize, step: usize, sop_row: bool, shift: u32) {
    let b0 = blk[off] as u32;
    let b1 = blk[off + step] as u32;
    let b2 = blk[off + 2 * step] as u32;
    let b3 = blk[off + 3 * step] as u32;
    let b4 = blk[off + 4 * step] as u32;
    let b5 = blk[off + 5 * step] as u32;
    let b6 = blk[off + 6 * step] as u32;
    let b7 = blk[off + 7 * step] as u32;

    let t0 = (-39409i32 as u32)
        .wrapping_mul(b7)
        .wrapping_sub(58980u32.wrapping_mul(b1));
    let t1 = 39410u32
        .wrapping_mul(b1)
        .wrapping_sub(58980u32.wrapping_mul(b7));
    let t2 = (-33410i32 as u32)
        .wrapping_mul(b5)
        .wrapping_sub(167963u32.wrapping_mul(b3));
    let t3 = 33410u32
        .wrapping_mul(b3)
        .wrapping_sub(167963u32.wrapping_mul(b5));
    let t4 = b3.wrapping_add(b7);
    let t5 = b1.wrapping_add(b5);
    let t6 = 77062u32
        .wrapping_mul(t4)
        .wrapping_add(51491u32.wrapping_mul(t5));
    let t7 = 77062u32
        .wrapping_mul(t5)
        .wrapping_sub(51491u32.wrapping_mul(t4));
    let t8 = 35470u32
        .wrapping_mul(b2)
        .wrapping_sub(85623u32.wrapping_mul(b6));
    let t9 = 35470u32
        .wrapping_mul(b6)
        .wrapping_add(85623u32.wrapping_mul(b2));
    let ta_in = b0.wrapping_sub(b4);
    let tb_in = b0.wrapping_add(b4);
    let (ta, tb) = if sop_row {
        (
            ta_in.wrapping_mul(1 << 16).wrapping_add(0x2000),
            tb_in.wrapping_mul(1 << 16).wrapping_add(0x2000),
        )
    } else {
        (
            ta_in.wrapping_add(32).wrapping_mul(1 << 16),
            tb_in.wrapping_add(32).wrapping_mul(1 << 16),
        )
    };

    let out = [
        t1.wrapping_add(t6).wrapping_add(t9).wrapping_add(tb),
        t3.wrapping_add(t7).wrapping_add(t8).wrapping_add(ta),
        t2.wrapping_add(t6).wrapping_sub(t8).wrapping_add(ta),
        t0.wrapping_add(t7).wrapping_sub(t9).wrapping_add(tb),
        0u32.wrapping_sub(t0.wrapping_add(t7))
            .wrapping_sub(t9)
            .wrapping_add(tb),
        0u32.wrapping_sub(t2.wrapping_add(t6))
            .wrapping_sub(t8)
            .wrapping_add(ta),
        0u32.wrapping_sub(t3.wrapping_add(t7))
            .wrapping_add(t8)
            .wrapping_add(ta),
        0u32.wrapping_sub(t1.wrapping_add(t6))
            .wrapping_add(t9)
            .wrapping_add(tb),
    ];
    for (k, o) in out.iter().enumerate() {
        blk[off + k * step] = (*o as i32) >> shift;
    }
}

/// `ff_mss34_dct_put`.
fn mss34_dct_put(dst: &mut [u8], stride: usize, block: &mut [i32; 64]) {
    for i in 0..8 {
        dct_template(block, i * 8, 1, true, 13);
    }
    for i in 0..8 {
        dct_template(block, i, 8, false, 22);
    }
    for j in 0..8 {
        for i in 0..8 {
            dst[j * stride + i] = clip_uint8(block[j * 8 + i] + 128);
        }
    }
}

// ---------------------------------------------------------------- frame

struct PicBuf {
    width: usize,
    height: usize,
    planes: [Vec<u8>; 3],
    linesize: [usize; 3],
}

impl PicBuf {
    fn new(width: usize, height: usize) -> Self {
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        Self {
            width,
            height,
            planes: [
                vec![0; width * height],
                vec![0; cw * ch],
                vec![0; cw * ch],
            ],
            linesize: [width, cw, cw],
        }
    }
}

struct Mss3Context {
    width: i32,
    height: i32,
    got_error: bool,
    coder: RangeCoder,
    btype: [BlockTypeContext; 3],
    fill_coder: [FillBlockCoder; 3],
    image_coder: [ImageBlockCoder; 3],
    dct_coder: [DctBlockCoder; 3],
    haar_coder: [HaarBlockCoder; 3],
    dctblock: [i32; 64],
    hblock: [i32; 256],
    pic: Option<PicBuf>,
}

impl Mss3Context {
    fn new(width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            got_error: false,
            coder: RangeCoder::new(),
            btype: std::array::from_fn(|_| BlockTypeContext::new()),
            fill_coder: std::array::from_fn(|_| FillBlockCoder::new()),
            image_coder: std::array::from_fn(|_| ImageBlockCoder::new()),
            dct_coder: std::array::from_fn(|i| DctBlockCoder::new(width, height, i != 0)),
            haar_coder: std::array::from_fn(|_| HaarBlockCoder::new()),
            dctblock: [0; 64],
            hblock: [0; 256],
            pic: None,
        }
    }

    /// `reset_coders`.
    fn reset_coders(&mut self, quality: i32) {
        for i in 0..3 {
            self.btype[i].last_type = SKIP_BLOCK;
            for j in 0..5 {
                self.btype[i].bt_model[j].reset();
            }
            self.fill_coder[i].fill_val = 0;
            self.fill_coder[i].coef_model.reset();
            self.image_coder[i].esc_model.reset();
            self.image_coder[i].vec_entry_model.reset();
            self.image_coder[i].vec_size_model.reset();
            for j in 0..125 {
                self.image_coder[i].vq_model[j].reset();
            }
            if self.dct_coder[i].quality != quality {
                self.dct_coder[i].quality = quality;
                mss34_gen_quant_mat(&mut self.dct_coder[i].qmat, quality, i == 0);
            }
            self.dct_coder[i].prev_dc.fill(0);
            self.dct_coder[i].dc_model.reset();
            self.dct_coder[i].sign_model.reset();
            self.dct_coder[i].ac_model.reset();
            if self.haar_coder[i].quality != quality {
                self.haar_coder[i].quality = quality;
                self.haar_coder[i].scale = 17 - 7 * quality / 50;
            }
            self.haar_coder[i].coef_hi_model.reset();
            self.haar_coder[i].coef_model.reset();
        }
    }

    /// `mss3_decode_frame` body. `Ok(None)` = packet skipped silently.
    fn decode_frame(&mut self, buf: &[u8]) -> Result<Option<AVFrame>, i32> {
        if buf.len() < HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let be32 = |o: usize| u32::from_be_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
        let be16 = |o: usize| u16::from_be_bytes([buf[o], buf[o + 1]]) as i32;

        let mut keyframe = be32(0);
        if keyframe & !0x301 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        keyframe = u32::from((keyframe & 1) == 0);
        let dec_x = be16(10);
        let dec_y = be16(12);
        let dec_width = be16(14);
        let dec_height = be16(16);
        if dec_x + dec_width > self.width
            || dec_y + dec_height > self.height
            || (dec_width | dec_height) & 0xF != 0
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let quality = buf[22] as i32;
        if !(1..=100).contains(&quality) {
            return Err(AVERROR_INVALIDDATA);
        }
        let payload = &buf[HEADER_SIZE..];

        if keyframe != 0 && payload.is_empty() {
            return Err(AVERROR_INVALIDDATA);
        }
        if keyframe == 0 && self.got_error {
            return Ok(None);
        }
        self.got_error = false;

        if self.pic.is_none() {
            self.pic = Some(PicBuf::new(self.width as usize, self.height as usize));
        }
        if payload.is_empty() {
            return Ok(Some(self.export_frame()));
        }

        self.reset_coders(quality);
        self.coder.init(payload);

        let mb_width = dec_width >> 4;
        let mb_height = dec_height >> 4;
        for y in 0..mb_height {
            for x in 0..mb_width {
                for i in 0..3 {
                    let blk_size = if i == 0 { 16usize } else { 8 };
                    let ls = self.pic.as_ref().unwrap().linesize[i];
                    let off = if i == 0 {
                        dec_x as usize + dec_y as usize * ls
                    } else {
                        (dec_x / 2) as usize + (dec_y / 2) as usize * ls
                    } + x as usize * blk_size
                        + y as usize * blk_size * ls;
                    let btype = decode_block_type(&mut self.coder, &mut self.btype[i]);
                    match btype {
                        FILL_BLOCK => decode_fill_block(
                            &mut self.coder,
                            &mut self.fill_coder[i],
                            &mut self.pic.as_mut().unwrap().planes[i][off..],
                            ls,
                            blk_size,
                        ),
                        IMAGE_BLOCK => decode_image_block(
                            &mut self.coder,
                            &mut self.image_coder[i],
                            &mut self.pic.as_mut().unwrap().planes[i][off..],
                            ls,
                            blk_size,
                        ),
                        DCT_BLOCK => decode_dct_block(
                            &mut self.coder,
                            &mut self.dct_coder[i],
                            &mut self.pic.as_mut().unwrap().planes[i][off..],
                            ls,
                            blk_size,
                            &mut self.dctblock,
                            x,
                            y,
                        ),
                        HAAR_BLOCK => decode_haar_block(
                            &mut self.coder,
                            &mut self.haar_coder[i],
                            &mut self.pic.as_mut().unwrap().planes[i][off..],
                            ls,
                            blk_size,
                            &mut self.hblock,
                        ),
                        _ => {}
                    }
                    if self.got_error || self.coder.got_error {
                        self.got_error = true;
                        return Err(AVERROR_INVALIDDATA);
                    }
                }
            }
        }

        Ok(Some(self.export_frame()))
    }

    fn export_frame(&self) -> AVFrame {
        let pic = self.pic.as_ref().unwrap();
        let mut frame = AVFrame::new();
        frame.width = pic.width as i32;
        frame.height = pic.height as i32;
        frame.format = AV_PIX_FMT_YUV420P;
        for p in 0..3 {
            frame.buf[p] = Some(AVBuffer::from_bytes(&pic.planes[p]));
            frame.linesize[p] = pic.linesize[p] as i32;
        }
        frame
    }
}

/// MSA1 decoder (`ff_msa1_decoder`, mss3.c).
pub struct Mss3Decoder {
    ctx: Option<Mss3Context>,
    width: i32,
    height: i32,
    queue: VecDeque<AVFrame>,
    flushed: bool,
}

impl Default for Mss3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mss3Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            ctx: None,
            width: 0,
            height: 0,
            queue: VecDeque::new(),
            flushed: false,
        }
    }
}

impl Decoder for Mss3Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width & 0xF != 0 || par.height & 0xF != 0 || par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.ctx = Some(Mss3Context::new(par.width, par.height));
        Ok(())
    }

    fn send_packet(&mut self, packet: Option<&AVPacket>) -> Result<(), i32> {
        match packet {
            None => {
                self.flushed = true;
                Ok(())
            }
            Some(pkt) => {
                let Some(ctx) = self.ctx.as_mut() else {
                    return Err(AVERROR_INVALIDDATA);
                };
                match ctx.decode_frame(pkt.data()) {
                    Ok(Some(f)) => {
                        self.queue.push_back(f);
                        Ok(())
                    }
                    Ok(None) => Ok(()),
                    Err(e) => Err(e),
                }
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
                    Err(rustmpeg_codec_core::traits::AVERROR_EAGAIN)
                }
            }
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MSA1
    }

    fn name(&self) -> &'static str {
        "msa1"
    }
}
