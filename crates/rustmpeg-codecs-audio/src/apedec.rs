//! APE (Monkey's Audio) decoder - port of apedec.c (release/9.1).
//! Range decoder + versioned entropy (0000/3860/3900/3930/3990),
//! predictors (3800/3930/3950) and adaptive Rice filters.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_APE;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::{av_crc, av_get_sample_fmt, AvCrcId, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

type I16 = i16;

const MAX_CHANNELS: usize = 2;
const HISTORY_SIZE: usize = 512;
const PREDICTOR_ORDER: usize = 8;
const PREDICTOR_SIZE: usize = 50;
const YDELAYA: usize = 18 + PREDICTOR_ORDER * 4;
const YDELAYB: usize = 18 + PREDICTOR_ORDER * 3;
const XDELAYA: usize = 18 + PREDICTOR_ORDER * 2;
const XDELAYB: usize = 18 + PREDICTOR_ORDER;
const YADAPTCOEFFSA: usize = 18;
const XADAPTCOEFFSA: usize = 14;
const YADAPTCOEFFSB: usize = 10;
const XADAPTCOEFFSB: usize = 5;

const APE_FRAMECODE_MONO_SILENCE: u32 = 1;
const APE_FRAMECODE_STEREO_SILENCE: u32 = 3;
const APE_FRAMECODE_PSEUDO_STEREO: u32 = 4;

const LEVEL_FAST: i32 = 1000;
const LEVEL_NORMAL: i32 = 2000;
const LEVEL_HIGH: i32 = 3000;
const LEVEL_EXTRA_HIGH: i32 = 4000;
const LEVEL_INSANE: i32 = 5000;

const APE_FILTER_LEVELS: usize = 3;
const FILTER_ORDERS: [[usize; 3]; 5] = [
    [0, 0, 0],
    [16, 0, 0],
    [64, 0, 0],
    [32, 256, 0],
    [16, 256, 1280],
];
const FILTER_FRACBITS: [[i32; 3]; 5] = [
    [0, 0, 0],
    [11, 0, 0],
    [11, 0, 0],
    [10, 13, 0],
    [11, 13, 15],
];

const CODE_BITS: u32 = 32;
const EXTRA_BITS: u32 = 7;
const BOTTOM_VALUE: u32 = 1 << 23;
const MODEL_ELEMENTS: usize = 64;

const COUNTS_3970: [u16; 22] = [
    0, 14824, 28224, 39348, 47855, 53994, 58171, 60926, 62682, 63786, 64463, 64878, 65126, 65276,
    65365, 65419, 65450, 65469, 65480, 65487, 65491, 65493,
];
const COUNTS_DIFF_3970: [u16; 21] = [
    14824, 13400, 11124, 8507, 6139, 4177, 2755, 1756, 1104, 677, 415, 248, 150, 89, 54, 31, 19, 11, 7, 4, 2,
];
const COUNTS_3980: [u16; 22] = [
    0, 19578, 36160, 48417, 56323, 60899, 63265, 64435, 64971, 65232, 65351, 65416, 65447, 65466,
    65476, 65482, 65485, 65488, 65490, 65491, 65492, 65493,
];
const COUNTS_DIFF_3980: [u16; 21] = [
    19578, 16582, 12257, 7906, 4576, 2366, 1170, 536, 261, 119, 65, 31, 19, 10, 6, 3, 3, 2, 1, 1, 1,
];

fn apesign(x: i32) -> i32 {
    (x < 0) as i32 - (x > 0) as i32
}

#[derive(Clone, Copy, Default)]
struct Rice {
    k: u32,
    ksum: u32,
}

#[derive(Clone)]
struct RangeCoder {
    low: u32,
    range: u32,
    help: u32,
    buffer: u32,
    data: Vec<u8>,
    pos: usize,
    error: bool,
}

impl RangeCoder {
    fn new() -> Self {
        Self { low: 0, range: 0, help: 0, buffer: 0, data: Vec::new(), pos: 0, error: false }
    }
    fn start(&mut self) {
        // range_start_decoding: ctx->rc.buffer = bytestream_get_byte(&ctx->ptr);
        // low = buffer >> (8 - EXTRA_BITS); range = 1 << EXTRA_BITS.
        let b = if self.pos < self.data.len() { self.data[self.pos] } else { 0 };
        self.pos += 1;
        self.buffer = b as u32;
        self.low = self.buffer >> (8 - EXTRA_BITS);
        self.range = 1u32 << EXTRA_BITS;
    }
    fn normalize(&mut self) {
        while self.range <= BOTTOM_VALUE {
            self.buffer <<= 8;
            if self.pos < self.data.len() {
                self.buffer += self.data[self.pos] as u32;
                self.pos += 1;
            } else {
                self.error = true;
            }
            self.low = (self.low << 8) | ((self.buffer >> 1) & 0xFF);
            self.range <<= 8;
        }
    }
    fn culfreq(&mut self, tot: u32) -> u32 {
        self.normalize();
        self.help = self.range / tot;
        self.low / self.help
    }
    fn culshift(&mut self, shift: u32) -> u32 {
        self.normalize();
        self.help = self.range >> shift;
        self.low / self.help
    }
    fn update(&mut self, sy_f: u32, lt_f: u32) {
        self.low = self.low.wrapping_sub(self.help.wrapping_mul(lt_f));
        self.range = self.help.wrapping_mul(sy_f);
    }
    fn decode_bits(&mut self, n: u32) -> u32 {
        let sym = self.culshift(n);
        self.update(1, sym);
        sym
    }
    fn get_symbol(&mut self, counts: &[u16; 22], diff: &[u16; 21]) -> u32 {
        let cf = self.culshift(16);
        if cf > 65492 {
            // C: symbol = cf - 65535 + 63; (cf > 65535 is an error signalled by
            // the caller, the symbol is still returned as unsigned).
            let symbol = cf.wrapping_sub(65535).wrapping_add(63);
            self.update(1, cf);
            if cf > 65535 {
                self.error = true;
            }
            return symbol;
        }
        let mut symbol = 0usize;
        // C: for (symbol = 0; counts[symbol + 1] <= cf; symbol++);
        // comparison is signed int: (int)counts[symbol+1] <= (int)cf.
        while symbol + 1 < counts.len() && (counts[symbol + 1] as i32) <= cf as i32 {
            symbol += 1;
        }
        self.update(diff[symbol] as u32, counts[symbol] as u32);
        symbol as u32
    }
}

fn get_unary_1(gb: &mut GetBitContext) -> u32 {
    // FFmpeg get_unary(gb, stop=1, len=get_bits_left(gb)):
    //   for (i = 0; i < len && stop_bit != 1; i++)
    //       stop_bit = get_bits1(gb);
    //   if (i > 0 && len <= 0) { skip_bits(gb, i - 1); } else ...
    // i.e. on exhaustion the final zero bit is not counted/consumed.
    let start = gb.get_bits_count();
    let len = gb.bits_left();
    let mut i = 0i32;
    let mut stop = 0u32;
    while i < len && stop != 1 {
        stop = gb.get_bits1();
        i += 1;
    }
    if i > 0 && gb.bits_left() == 0 && stop == 0 && len == i {
        // rewind one bit
        let skip = i - 1;
        gb.skip_bits_long(-((gb.get_bits_count() - start) - skip));
    }
    i.max(0) as u32
}

fn update_rice(rice: &mut Rice, x: u32) {
    let lim = if rice.k != 0 { 1u32 << (rice.k + 4) } else { 0 };
    // C: ksum += ((x + 1) / 2) - ((ksum + 16) >> 5); both terms use old ksum.
    let delta = ((x.wrapping_add(1)) / 2).wrapping_sub((rice.ksum.wrapping_add(16)) >> 5);
    rice.ksum = rice.ksum.wrapping_add(delta);
    if rice.ksum < lim {
        rice.k = rice.k.saturating_sub(1);
    } else if rice.ksum >= (1u32 << (rice.k + 5)) && rice.k < 24 {
        rice.k += 1;
    }
}

fn unsign(x: u32) -> i32 {
    (((x >> 1) as i32) ^ (((x & 1) as i32).wrapping_sub(1))).wrapping_add(1)
}

#[derive(Clone)]
struct Predictor {
    buf: Vec<i32>,
    buf_pos: usize,
    last_a: [i32; 2],
    filter_a: [i32; 2],
    filter_b: [i32; 2],
    coeffs_a: [[i32; 4]; 2],
    coeffs_b: [[i32; 5]; 2],
    sample_pos: usize,
}

#[derive(Clone)]
struct Predictor64 {
    buf: Vec<i64>,
    buf_pos: usize,
    last_a: [i64; 2],
    filter_a: [i64; 2],
    filter_b: [i64; 2],
    coeffs_a: [[i64; 4]; 2],
    coeffs_b: [[i64; 5]; 2],
}

#[derive(Clone)]
struct ApeFilter {
    coeffs: Vec<i16>,
    historybuffer: Vec<i16>,
    delay_pos: usize,      // index into historybuffer where delay points
    adapt_pos: usize,      // index into historybuffer where adaptcoeffs points
    order: usize,
    avg: u32,
}

impl Default for ApeFilter {
    fn default() -> Self {
        Self::new(1)
    }
}

impl ApeFilter {
    fn new(order: usize) -> Self {
        // layout per channel: coeffs[order], history[2*order ...], but C allocates
        // order*3 + HISTORY_SIZE per filter slot shared by 2 channels.
        // We allocate independent per-channel state sized order*2 + HISTORY_SIZE.
        Self {
            coeffs: vec![0; order],
            historybuffer: vec![0; order * 2 + HISTORY_SIZE],
            delay_pos: order * 2,
            adapt_pos: order,
            order,
            avg: 0,
        }
    }
    fn reset(&mut self) {
        for v in self.coeffs.iter_mut() { *v = 0; }
        for v in self.historybuffer.iter_mut() { *v = 0; }
        self.delay_pos = self.order * 2;
        self.adapt_pos = self.order;
        self.avg = 0;
    }
}

struct ApeState {
    channels: i32,
    samples: i32,
    bps: i32,
    sample_rate: i32,
    fileversion: i32,
    compression_level: i32,
    fset: usize,
    flags: i32,
    crc: u32,
    crc_state: u32,
    frameflags: u32,
    predictor: Predictor,
    predictor64: Predictor64,
    filters: [Vec<ApeFilter>; APE_FILTER_LEVELS],
    rc: RangeCoder,
    rice_x: Rice,
    rice_y: Rice,
    gb_data: Vec<u8>,
    gb_bitpos: i32,
    gb_valid: bool,
    data: Vec<u8>,
    data_pos: usize,
    blocks_per_loop: i32,
    error: bool,
    interim_mode: i32,
}

impl ApeState {
    fn new() -> Self {
        Self {
            channels: 1,
            samples: 0,
            bps: 16,
            sample_rate: 44100,
            fileversion: 3990,
            compression_level: LEVEL_NORMAL,
            fset: 1,
            flags: 0,
            crc: 0,
            crc_state: u32::MAX,
            frameflags: 0,
            predictor: Predictor {
                buf: vec![0; HISTORY_SIZE + PREDICTOR_SIZE],
                buf_pos: 0,
                last_a: [0; 2],
                filter_a: [0; 2],
                filter_b: [0; 2],
                coeffs_a: [[0; 4]; 2],
                coeffs_b: [[0; 5]; 2],
                sample_pos: 0,
            },
            predictor64: Predictor64 {
                buf: vec![0; HISTORY_SIZE + PREDICTOR_SIZE],
                buf_pos: 0,
                last_a: [0; 2],
                filter_a: [0; 2],
                filter_b: [0; 2],
                coeffs_a: [[0; 4]; 2],
                coeffs_b: [[0; 5]; 2],
            },
            filters: [Vec::new(), Vec::new(), Vec::new()],
            rc: RangeCoder::new(),
            rice_x: Rice::default(),
            rice_y: Rice::default(),
            gb_data: Vec::new(),
            gb_bitpos: 0,
            gb_valid: false,
            data: Vec::new(),
            data_pos: 0,
            blocks_per_loop: 4608,
            error: false,
            interim_mode: 0,
        }
    }

    fn init_predictor(&mut self) {
        for v in self.predictor.buf.iter_mut() { *v = 0; }
        for v in self.predictor64.buf.iter_mut() { *v = 0; }
        self.predictor.buf_pos = 0;
        self.predictor64.buf_pos = 0;
        if self.fileversion < 3930 {
            if self.compression_level == LEVEL_FAST {
                self.predictor.coeffs_a[0] = [375, 0, 0, 0];
                self.predictor.coeffs_a[1] = [375, 0, 0, 0];
            } else {
                self.predictor.coeffs_a[0] = [64, 115, 64, 0];
                self.predictor.coeffs_a[1] = [64, 115, 64, 0];
            }
        } else {
            self.predictor.coeffs_a[0] = [360, 317, -109, 98];
            self.predictor.coeffs_a[1] = [360, 317, -109, 98];
            self.predictor64.coeffs_a[0] = [360, 317, -109, 98];
            self.predictor64.coeffs_a[1] = [360, 317, -109, 98];
        }
        self.predictor.coeffs_b = [[0; 5]; 2];
        self.predictor64.coeffs_b = [[0; 5]; 2];
        if self.fileversion < 3930 {
            self.predictor.coeffs_b[0] = [740, 0, 0, 0, 0];
            self.predictor.coeffs_b[1] = [740, 0, 0, 0, 0];
        }
        self.predictor.filter_a = [0; 2];
        self.predictor.filter_b = [0; 2];
        self.predictor.last_a = [0; 2];
        self.predictor64.filter_a = [0; 2];
        self.predictor64.filter_b = [0; 2];
        self.predictor64.last_a = [0; 2];
        self.predictor.sample_pos = 0;
    }

    fn init_entropy(&mut self, data: &[u8], start: usize) -> Result<(), i32> {
        // data already byte-swapped by caller (bswap_buf over words)
        if self.fileversion >= 3900 {
            if data.len().saturating_sub(start) < 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.crc = u32::from_be_bytes([data[start], data[start + 1], data[start + 2], data[start + 3]]);
            self.data_pos = start + 4;
        } else {
            // gb_data/bitpos preset by caller; read CRC (32 bits) at current bitpos
            let gb_buf = self.gb_data.clone();
            let mut gb = GetBitContext::init_get_bits(&gb_buf);
            gb.skip_bits_long(self.gb_bitpos);
            self.crc = gb.get_bits_long(32);
            self.gb_bitpos = gb.get_bits_count();
            self.gb_valid = true;
            self.data_pos = start;
        }
        self.frameflags = 0;
        self.crc_state = u32::MAX;
        if self.fileversion > 3820 && (self.crc & 0x8000_0000) != 0 {
            self.crc &= !0x8000_0000u32;
            if data.len().saturating_sub(self.data_pos) < 6 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.frameflags = u32::from_be_bytes([
                data[self.data_pos], data[self.data_pos + 1], data[self.data_pos + 2], data[self.data_pos + 3],
            ]);
            self.data_pos += 4;
        }
        self.rice_x = Rice { k: 10, ksum: (1 << 10) * 16 };
        self.rice_y = Rice { k: 10, ksum: (1 << 10) * 16 };
        // range coder works on remaining data (post-swap stream after headers)
        self.rc.data = data[self.data_pos..].to_vec();
        self.rc.pos = 0;
        self.rc.low = 0;
        self.rc.range = 0;
        self.rc.help = 0;
        self.rc.buffer = 0;
        self.rc.error = false;
        if self.fileversion >= 3900 {
            // ctx->ptr++; range_start_decoding(ctx);
            self.rc.pos += 1;
            self.rc.start();
        }
        Ok(())
    }
}

// ---- entropy value decoders ----

fn rice_decode_3860(gb: &mut GetBitContext, rice: &mut Rice, fileversion: i32) -> u32 {
    let mut overflow = get_unary_1(gb);
    if fileversion > 3880 {
        while overflow >= 16 {
            overflow -= 16;
            rice.k = rice.k.wrapping_add(4);
        }
    }
    let x: u32 = if rice.k == 0 {
        overflow
    } else if rice.k <= 16 {
        (overflow << rice.k) + gb.get_bits(rice.k as i32)
    } else {
        overflow << 16
    };
    rice.ksum = rice.ksum.wrapping_add(x);
    rice.ksum = rice.ksum.wrapping_sub((rice.ksum + 8) >> 4);
    let lim = if rice.k != 0 { 1u32 << (rice.k + 4) } else { 0 };
    if rice.ksum < lim {
        rice.k = rice.k.saturating_sub(1);
    } else if rice.ksum >= (1u32 << (rice.k + 5)) && rice.k < 24 {
        rice.k += 1;
    }
    x
}

fn value_3900(s: &mut ApeState, rice: &mut Rice) -> i32 {
    let mut overflow = s.rc.get_symbol(&COUNTS_3970, &COUNTS_DIFF_3970);
    let tmpk: i32 = if overflow == (MODEL_ELEMENTS - 1) as u32 {
        overflow = 0;
        s.rc.decode_bits(5) as i32
    } else if rice.k < 1 {
        0
    } else {
        rice.k as i32 - 1
    };
    let x: u32 = if tmpk <= 16 || s.fileversion < 3910 {
        if tmpk > 23 {
            s.error = true;
            return 0;
        }
        if tmpk > 0 { s.rc.decode_bits(tmpk as u32) } else { 0 }
    } else if tmpk <= 31 {
        let lo = s.rc.decode_bits(16);
        let hi = s.rc.decode_bits((tmpk - 16) as u32);
        lo | (hi << 16)
    } else {
        s.error = true;
        return 0;
    };
    let x = x.wrapping_add(overflow << tmpk);
    update_rice(rice, x);
    unsign(x)
}

fn value_3990(s: &mut ApeState, rice: &mut Rice) -> i32 {
    let pivot = (rice.ksum >> 5).max(1);
    let mut overflow = s.rc.culshift(16);
    if overflow > 65492 {
        // C range_get_symbol: symbol = cf - 65535 + 63; update(1, cf);
        // if (cf > 65535) ctx->error = 1;
        let symbol = overflow.wrapping_sub(65535).wrapping_add(63);
        s.rc.update(1, overflow);
        if overflow > 65535 {
            s.rc.error = true;
        }
        overflow = symbol;
    } else {
        let mut symbol = 0usize;
        while symbol + 1 < COUNTS_3980.len() && (COUNTS_3980[symbol + 1] as i32) <= overflow as i32 {
            symbol += 1;
        }
        s.rc.update(COUNTS_DIFF_3980[symbol] as u32, COUNTS_3980[symbol] as u32);
        overflow = symbol as u32;
    }
    if false && s.rc.error {
        return 0;
    }
    if overflow == (MODEL_ELEMENTS - 1) as u32 {
        overflow = s.rc.decode_bits(16) << 16;
        overflow |= s.rc.decode_bits(16);
    }
    let base: u32 = if pivot < 0x10000 {
        let b = s.rc.culfreq(pivot);
        s.rc.update(1, b);
        b
    } else {
        let mut base_hi = pivot as i32;
        let mut bbits = 0u32;
        while base_hi & !0xFFFF != 0 {
            base_hi >>= 1;
            bbits += 1;
        }
        let bh = s.rc.culfreq((base_hi + 1) as u32);
        s.rc.update(1, bh);
        let bl = s.rc.culfreq(1 << bbits);
        s.rc.update(1, bl);
        (bh << bbits).wrapping_add(bl)
    };
    let x = base.wrapping_add(overflow.wrapping_mul(pivot));
    update_rice(rice, x);
    unsign(x)
}

fn get_k(ksum: u32) -> u32 {
    // av_log2(ksum) + !!ksum
    if ksum == 0 { 0 } else { 31 - ksum.leading_zeros() + 1 }
}

fn decode_array_0000(s: &mut ApeState, gb: &mut GetBitContext, out: &mut [i32], rice_is_x: bool, n: usize) {
    let mut rice = if rice_is_x { s.rice_x } else { s.rice_y };
    let mut ksum: u32 = 0;
    let first = n.min(5);
    for i in 0..first {
        let v = get_rice_ook(gb, 10);
        out[i] = v as i32;
        ksum += v;
    }
    if n <= 5 {
        for v in out[..n].iter_mut() {
            *v = unsign(*v as u32);
        }
        if rice_is_x { s.rice_x = rice; } else { s.rice_y = rice; }
        return;
    }
    let mut k = get_k(ksum / 10);
    if k >= 24 {
        s.error = true;
        return;
    }
    let mut i = first;
    let mid = n.min(64);
    while i < mid {
        let v = get_rice_ook(gb, k as i32);
        out[i] = v as i32;
        ksum += v;
        k = get_k(ksum / ((i as u32 + 1) * 2));
        if k >= 24 {
            s.error = true;
            return;
        }
        i += 1;
    }
    if n <= 64 {
        for v in out[..n].iter_mut() {
            *v = unsign(*v as u32);
        }
        if rice_is_x { s.rice_x = rice; } else { s.rice_y = rice; }
        return;
    }
    k = get_k(ksum >> 7);
    let mut ksummax: u32 = 1 << (k + 7);
    let mut ksummin: u32 = if k != 0 { 1 << (k + 6) } else { 0 };
    while i < n {
        if gb.bits_left() < 1 {
            s.error = true;
            return;
        }
        let v = get_rice_ook(gb, k as i32);
        out[i] = v as i32;
        ksum = ksum.wrapping_add(v).wrapping_sub(out[i - 64] as u32);
        while ksum < ksummin {
            k -= 1;
            ksummin = if k != 0 { ksummin >> 1 } else { 0 };
            ksummax >>= 1;
        }
        while ksum >= ksummax {
            k += 1;
            if k > 24 {
                s.error = true;
                return;
            }
            ksummax <<= 1;
            ksummin = if ksummin != 0 { ksummin << 1 } else { 128 };
        }
        i += 1;
    }
    for v in out[..n].iter_mut() {
        *v = unsign(*v as u32);
    }
    if rice_is_x { s.rice_x = rice; } else { s.rice_y = rice; }
}

fn get_rice_ook(gb: &mut GetBitContext, k: i32) -> u32 {
    let mut x = get_unary_1(gb);
    if k != 0 {
        x = (x << k) | gb.get_bits(k);
    }
    x
}

// ---- entropy dispatch ----

fn entropy_decode(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize, mono: bool) {
    if s.fileversion < 3900 {
        let data = std::mem::take(&mut s.gb_data);
        let mut gb = GetBitContext::init_get_bits(&data);
        gb.skip_bits_long(s.gb_bitpos);
        if s.fileversion < 3860 {
            decode_array_0000(s, &mut gb, &mut decoded[0], false, count);
            if !mono && !s.error {
                decode_array_0000(s, &mut gb, &mut decoded[1], true, count);
            }
        } else {
            for i in 0..count {
                let x = rice_decode_3860(&mut gb, &mut s.rice_y, s.fileversion);
                decoded[0][i] = unsign(x);
            }
            if !mono {
                for i in 0..count {
                    let x = rice_decode_3860(&mut gb, &mut s.rice_x, s.fileversion);
                    decoded[1][i] = unsign(x);
                }
            }
        }
        s.gb_bitpos = gb.get_bits_count();
        s.gb_data = data;
        return;
    }
    // range-coder based: 3900 mono uses value_3900 with riceY; stereo branches by version
    if s.fileversion < 3990 && s.fileversion >= 3930 && !mono {
        // stereo_3930: interleaved 3900
        for i in 0..count {
            let mut ry = s.rice_y;
            decoded[0][i] = value_3900(s, &mut ry);
            s.rice_y = ry;
            let mut rx = s.rice_x;
            decoded[1][i] = value_3900(s, &mut rx);
            s.rice_x = rx;
        }
        if s.rc.error { s.error = true; }
        return;
    }
    if s.fileversion < 3990 {
        // mono_3900 / stereo_3900 (sequential channels with restart)
        for i in 0..count {
            let mut r = s.rice_y;
            decoded[0][i] = value_3900(s, &mut r);
            s.rice_y = r;
        }
        if !mono {
            s.rc.normalize();
            // ptr -= 1; range_start_decoding
            if s.rc.pos > 0 {
                s.rc.pos -= 1;
            }
            s.rc.start();
            for i in 0..count {
                let mut r = s.rice_x;
                decoded[1][i] = value_3900(s, &mut r);
                s.rice_x = r;
            }
        }
        if s.rc.error { s.error = true; }
        return;
    }
    // 3990
    if !mono {
        for i in 0..count {
            let mut ry = s.rice_y;
            decoded[0][i] = value_3990(s, &mut ry);
            s.rice_y = ry;
            let mut rx = s.rice_x;
            decoded[1][i] = value_3990(s, &mut rx);
            s.rice_x = rx;
        }
    } else {
        for i in 0..count {
            let mut r = s.rice_y;
            decoded[0][i] = value_3990(s, &mut r);
            s.rice_y = r;
        }
    }
    if s.rc.error { s.error = true; }
}

// ---- long filters (3800 era, applied to decoded residuals in place) ----

fn long_filter_high(buffer: &mut [i32], order: usize, shift: u32, length: usize) {
    if order >= length || order == 0 {
        return;
    }
    let mut coeffs = vec![0i32; order];
    let mut delay = vec![0i32; order * 2];
    let mut delay_pos = 0usize;
    for i in 0..order {
        delay[i] = buffer[i];
    }
    for i in order..length {
        let mut dotprod: i32 = 0;
        let sign = apesign(buffer[i]);
        if sign == 1 {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[delay_pos + j].wrapping_mul(coeffs[j] as u32 as i32));
                coeffs[j] = coeffs[j].wrapping_add((delay[delay_pos + j] >> 31) | 1);
            }
        } else if sign == -1 {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[delay_pos + j].wrapping_mul(coeffs[j] as u32 as i32));
                coeffs[j] = coeffs[j].wrapping_sub((delay[delay_pos + j] >> 31) | 1);
            }
        } else {
            for j in 0..order {
                dotprod = dotprod.wrapping_add(delay[delay_pos + j].wrapping_mul(coeffs[j] as u32 as i32));
            }
        }
        buffer[i] = buffer[i].wrapping_sub(dotprod >> shift);
        delay_pos += 1;
        delay[delay_pos + order - 1] = buffer[i];
        if delay_pos == 256 {
            delay.copy_within(256..256 + order, 0);
            for v in delay.iter_mut().skip(order) { *v = 0; }
            delay_pos = 0;
        }
    }
}

fn long_filter_ehigh(buffer: &mut [i32], length: usize) {
    let mut delay = [0i32; 8];
    let mut coeffs = [0u32; 8];
    for i in 0..length {
        let mut dotprod: i32 = 0;
        let sign = apesign(buffer[i]);
        for j in (0..8).rev() {
            dotprod = dotprod.wrapping_add((delay[j] as u32).wrapping_mul(coeffs[j]) as i32);
            coeffs[j] = coeffs[j].wrapping_add((((delay[j] >> 31) | 1) * sign) as u32);
        }
        for j in (1..8).rev() {
            delay[j] = delay[j - 1];
        }
        delay[0] = buffer[i];
        buffer[i] = buffer[i].wrapping_sub(dotprod >> 9);
    }
}

// ---- predictors ----

fn filter_fast(p: &mut Predictor, decoded: i32, filter: usize, delay_a: usize) -> i32 {
    let idx = p.buf_pos + delay_a;
    p.buf[idx] = p.last_a[filter];
    if p.sample_pos < 3 {
        p.last_a[filter] = decoded;
        p.filter_a[filter] = decoded;
        return decoded;
    }
    let prediction_a = p.buf[idx].wrapping_mul(2).wrapping_sub(p.buf[idx - 1]);
    p.last_a[filter] = decoded.wrapping_add((prediction_a.wrapping_mul(p.coeffs_a[filter][0])) >> 9);
    if (decoded ^ prediction_a) > 0 {
        p.coeffs_a[filter][0] = p.coeffs_a[filter][0].wrapping_add(1);
    } else {
        p.coeffs_a[filter][0] = p.coeffs_a[filter][0].wrapping_sub(1);
    }
    p.filter_a[filter] = p.filter_a[filter].wrapping_add(p.last_a[filter]);
    p.filter_a[filter]
}

fn filter_3800(p: &mut Predictor, decoded: u32, filter: usize, delay_a: usize, delay_b: usize, start: i32, shift: u32) -> i32 {
    let decoded = decoded as i32;
    let ia = p.buf_pos + delay_a;
    let ib = p.buf_pos + delay_b;
    p.buf[ia] = p.last_a[filter];
    p.buf[ib] = p.filter_b[filter];
    if (p.sample_pos as i32) < start {
        let prediction_a = decoded.wrapping_add(p.filter_a[filter]);
        p.last_a[filter] = decoded;
        p.filter_b[filter] = decoded;
        p.filter_a[filter] = prediction_a;
        return prediction_a;
    }
    let d2 = p.buf[ia];
    let d1 = (p.buf[ia] as u32).wrapping_sub(p.buf[ia - 1] as u32).wrapping_mul(2) as i32;
    let d0 = p.buf[ia].wrapping_add((p.buf[ia - 2] as u32).wrapping_sub(p.buf[ia - 1] as u32).wrapping_mul(8) as i32);
    let d3 = p.buf[ib].wrapping_mul(2).wrapping_sub(p.buf[ib - 1]);
    let d4 = p.buf[ib];
    let prediction_a = d0.wrapping_mul(p.coeffs_a[filter][0])
        .wrapping_add(d1.wrapping_mul(p.coeffs_a[filter][1]))
        .wrapping_add(d2.wrapping_mul(p.coeffs_a[filter][2]));
    let sign = apesign(decoded);
    p.coeffs_a[filter][0] = p.coeffs_a[filter][0].wrapping_add(((((d0 >> 30) & 2) - 1) * sign));
    p.coeffs_a[filter][1] = p.coeffs_a[filter][1].wrapping_add(((((d1 >> 28) & 8) - 4) * sign));
    p.coeffs_a[filter][2] = p.coeffs_a[filter][2].wrapping_add(((((d2 >> 28) & 8) - 4) * sign));
    let prediction_b = d3.wrapping_mul(p.coeffs_b[filter][0])
        .wrapping_sub(d4.wrapping_mul(p.coeffs_b[filter][1]));
    p.last_a[filter] = decoded.wrapping_add(prediction_a >> 11);
    let sign2 = apesign(p.last_a[filter]);
    p.coeffs_b[filter][0] = p.coeffs_b[filter][0].wrapping_add(((((d3 >> 29) & 4) - 2) * sign2));
    p.coeffs_b[filter][1] = p.coeffs_b[filter][1].wrapping_sub(((((d4 >> 30) & 2) - 1) * sign2));
    p.filter_b[filter] = p.last_a[filter].wrapping_add(prediction_b >> shift);
    p.filter_a[filter] = p.filter_b[filter]
        .wrapping_add(((p.filter_a[filter] as u32).wrapping_mul(31) >> 5) as i32);
    p.filter_a[filter]
}

fn predictor_advance(p: &mut Predictor) {
    p.buf_pos += 1;
    p.sample_pos += 1;
    if p.buf_pos == HISTORY_SIZE {
        p.buf.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
        p.buf_pos = 0;
    }
}

fn predictor_decode_3800(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize, mono: bool) {
    let mut start = 4i32;
    let mut shift = 10u32;
    if s.compression_level == LEVEL_HIGH {
        start = 16;
        long_filter_high(&mut decoded[0], 16, 9, count);
        if !mono {
            long_filter_high(&mut decoded[1], 16, 9, count);
        }
    } else if s.compression_level == LEVEL_EXTRA_HIGH {
        let mut order = 128usize;
        let mut shift2 = 11u32;
        if s.fileversion >= 3830 {
            order <<= 1;
            shift += 1;
            shift2 += 1;
            if count > order {
                let mut tmp: Vec<i32> = decoded[0][order..count].to_vec();
                long_filter_ehigh(&mut tmp, count - order);
                decoded[0][order..count].copy_from_slice(&tmp);
                if !mono {
                    let mut tmp: Vec<i32> = decoded[1][order..count].to_vec();
                    long_filter_ehigh(&mut tmp, count - order);
                    decoded[1][order..count].copy_from_slice(&tmp);
                }
            }
        }
        start = order as i32;
        long_filter_high(&mut decoded[0], order, shift2, count);
        if !mono {
            long_filter_high(&mut decoded[1], order, shift2, count);
        }
    }
    predictor_loop_3800(s, decoded, count, start, shift, mono);
}

fn predictor_loop_3800(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize, start: i32, shift: u32, mono: bool) {
    let fast = s.compression_level == LEVEL_FAST;
    for i in 0..count {
        if !mono {
            let x = decoded[0][i];
            let y = decoded[1][i];
            if fast {
                decoded[0][i] = filter_fast(&mut s.predictor, y, 0, YDELAYA);
                decoded[1][i] = filter_fast(&mut s.predictor, x, 1, XDELAYA);
            } else {
                decoded[0][i] = filter_3800(&mut s.predictor, y as u32, 0, YDELAYA, YDELAYB, start, shift);
                decoded[1][i] = filter_3800(&mut s.predictor, x as u32, 1, XDELAYA, XDELAYB, start, shift);
            }
        } else if fast {
            let v = decoded[0][i];
            decoded[0][i] = filter_fast(&mut s.predictor, v, 0, YDELAYA);
        } else {
            let v = decoded[0][i];
            decoded[0][i] = filter_3800(&mut s.predictor, v as u32, 0, YDELAYA, YDELAYB, start, shift);
        }
        predictor_advance(&mut s.predictor);
    }
}

fn predictor_update_3930(p: &mut Predictor, decoded: i32, filter: usize, delay_a: usize) -> i32 {
    let ia = p.buf_pos + delay_a;
    p.buf[ia] = p.last_a[filter];
    let d0 = p.buf[ia] as u32;
    let d1 = (p.buf[ia] as u32).wrapping_sub(p.buf[ia - 1] as u32);
    let d2 = (p.buf[ia - 1] as u32).wrapping_sub(p.buf[ia - 2] as u32);
    let d3 = (p.buf[ia - 2] as u32).wrapping_sub(p.buf[ia - 3] as u32);
    let prediction_a = (d0 as i32).wrapping_mul(p.coeffs_a[filter][0])
        .wrapping_add((d1 as i32).wrapping_mul(p.coeffs_a[filter][1]))
        .wrapping_add((d2 as i32).wrapping_mul(p.coeffs_a[filter][2]))
        .wrapping_add((d3 as i32).wrapping_mul(p.coeffs_a[filter][3]));
    p.last_a[filter] = decoded.wrapping_add(prediction_a >> 9);
    p.filter_a[filter] = p.last_a[filter]
        .wrapping_add(((p.filter_a[filter] as u32).wrapping_mul(31) >> 5) as i32);
    let sign = apesign(decoded);
    p.coeffs_a[filter][0] = p.coeffs_a[filter][0].wrapping_add((((d0 as i32) < 0) as i32 * 2 - 1) * sign);
    p.coeffs_a[filter][1] = p.coeffs_a[filter][1].wrapping_add((((d1 as i32) < 0) as i32 * 2 - 1) * sign);
    p.coeffs_a[filter][2] = p.coeffs_a[filter][2].wrapping_add((((d2 as i32) < 0) as i32 * 2 - 1) * sign);
    p.coeffs_a[filter][3] = p.coeffs_a[filter][3].wrapping_add((((d3 as i32) < 0) as i32 * 2 - 1) * sign);
    p.filter_a[filter]
}

fn predictor64_advance(p: &mut Predictor64) {
    p.buf_pos += 1;
    if p.buf_pos == HISTORY_SIZE {
        p.buf.copy_within(HISTORY_SIZE..HISTORY_SIZE + PREDICTOR_SIZE, 0);
        p.buf_pos = 0;
    }
}

fn predictor_update_filter(p: &mut Predictor64, decoded: i32, filter: usize, delay_a: usize, delay_b: usize, adapt_a: usize, adapt_b: usize, interim_mode: bool) -> i32 {
    let ia = p.buf_pos + delay_a;
    let ib = p.buf_pos + delay_b;
    let aa = p.buf_pos + adapt_a;
    let ab = p.buf_pos + adapt_b;
    p.buf[ia] = p.last_a[filter];
    p.buf[aa] = apesign(p.buf[ia] as i32) as i64;
    p.buf[ia - 1] = (p.buf[ia] as u64).wrapping_sub(p.buf[ia - 1] as u64) as i64;
    p.buf[aa - 1] = apesign(p.buf[ia - 1] as i32) as i64;
    let prediction_a = p.buf[ia].wrapping_mul(p.coeffs_a[filter][0])
        .wrapping_add(p.buf[ia - 1].wrapping_mul(p.coeffs_a[filter][1]))
        .wrapping_add(p.buf[ia - 2].wrapping_mul(p.coeffs_a[filter][2]))
        .wrapping_add(p.buf[ia - 3].wrapping_mul(p.coeffs_a[filter][3]));
    p.buf[ib] = p.filter_a[filter ^ 1]
        .wrapping_sub(((p.filter_b[filter] as u64).wrapping_mul(31) as i64) >> 5);
    p.buf[ab] = apesign(p.buf[ib] as i32) as i64;
    p.buf[ib - 1] = (p.buf[ib] as u64).wrapping_sub(p.buf[ib - 1] as u64) as i64;
    p.buf[ab - 1] = apesign(p.buf[ib - 1] as i32) as i64;
    p.filter_b[filter] = p.filter_a[filter ^ 1];
    let prediction_b = p.buf[ib].wrapping_mul(p.coeffs_b[filter][0])
        .wrapping_add(p.buf[ib - 1].wrapping_mul(p.coeffs_b[filter][1]))
        .wrapping_add(p.buf[ib - 2].wrapping_mul(p.coeffs_b[filter][2]))
        .wrapping_add(p.buf[ib - 3].wrapping_mul(p.coeffs_b[filter][3]))
        .wrapping_add(p.buf[ib - 4].wrapping_mul(p.coeffs_b[filter][4]));
    if !interim_mode {
        // C: (int32_t)(decoded + (unsigned)((int32_t)(predA + (predB >> 1)) >> 10))
        let shifted = ((prediction_a.wrapping_add(prediction_b >> 1) as i32) >> 10) as u32;
        p.last_a[filter] = (decoded as u32).wrapping_add(shifted) as i32 as i64;
    } else {
        // C: decoded + ((int64_t)((uint64_t)predA + (predB >> 1)) >> 10)
        let shifted = ((prediction_a as u64).wrapping_add((prediction_b >> 1) as u64) as i64) >> 10;
        p.last_a[filter] = (decoded as i64).wrapping_add(shifted);
    }
    // C: lastA + ((int64_t)(filterA * 31ULL) >> 5) -- arithmetic shift.
    p.filter_a[filter] = p.last_a[filter]
        .wrapping_add(((p.filter_a[filter] as u64).wrapping_mul(31) as i64) >> 5);
    let sign = apesign(decoded) as i64;
    p.coeffs_a[filter][0] = p.coeffs_a[filter][0].wrapping_add(p.buf[aa] * sign);
    p.coeffs_a[filter][1] = p.coeffs_a[filter][1].wrapping_add(p.buf[aa - 1] * sign);
    p.coeffs_a[filter][2] = p.coeffs_a[filter][2].wrapping_add(p.buf[aa - 2] * sign);
    p.coeffs_a[filter][3] = p.coeffs_a[filter][3].wrapping_add(p.buf[aa - 3] * sign);
    p.coeffs_b[filter][0] = p.coeffs_b[filter][0].wrapping_add(p.buf[ab] * sign);
    p.coeffs_b[filter][1] = p.coeffs_b[filter][1].wrapping_add(p.buf[ab - 1] * sign);
    p.coeffs_b[filter][2] = p.coeffs_b[filter][2].wrapping_add(p.buf[ab - 2] * sign);
    p.coeffs_b[filter][3] = p.coeffs_b[filter][3].wrapping_add(p.buf[ab - 3] * sign);
    p.coeffs_b[filter][4] = p.coeffs_b[filter][4].wrapping_add(p.buf[ab - 4] * sign);
    p.filter_a[filter] as i32
}

fn ffnabs(x: i32) -> i32 {
    if x <= 0 { x } else { -x }
}

fn predictor_decode_3950(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize) {
    // apply filters first (done by caller)
    let mut p_default = s.predictor64.clone();
    let stereo = s.channels == 2;
    let num_passes = if s.interim_mode == -1 { 2 } else { 1 };
    let mut p_interim = p_default.clone();
    let mut interim_data: [Vec<i32>; 2] = [vec![0; count], vec![0; count]];
    if num_passes > 1 {
        interim_data[0].copy_from_slice(&decoded[0][..count]);
        interim_data[1].copy_from_slice(&decoded[1][..count]);
    }
    for pass in 0..num_passes {
        let interim_mode = s.interim_mode > 0 || pass != 0;
        let (chan0, chan1) = if pass != 0 {
            interim_data.split_at_mut(1)
        } else {
            decoded.split_at_mut(1)
        };
        let data0: &mut [i32] = &mut chan0[0];
        let data1: &mut [i32] = &mut chan1[0];
        let p: &mut Predictor64 = if pass != 0 { &mut p_interim } else { &mut p_default };
        p.buf_pos = 0;
        for i in 0..count {
            let a0 = predictor_update_filter(p, data0[i], 0, YDELAYA, YDELAYB, YADAPTCOEFFSA, YADAPTCOEFFSB, interim_mode);
            let a1 = if stereo {
                predictor_update_filter(p, data1[i], 1, XDELAYA, XDELAYB, XADAPTCOEFFSA, XADAPTCOEFFSB, interim_mode)
            } else {
                0
            };
            data0[i] = a0;
            if stereo {
                data1[i] = a1;
            }
            if num_passes > 1 {
                // C: left = a1 - (unsigned)(a0 / 2); right = left + (unsigned)a0;
                //    FFMIN(FFNABS(left), FFNABS(right)) < -(1 << 23)
                let left = a1.wrapping_sub(a0 / 2);
                let right = left.wrapping_add(a0);
                if ffnabs(left).min(ffnabs(right)) < -(1 << 23) {
                    s.interim_mode = i32::from(!interim_mode);
                    break;
                }
            }
            predictor64_advance(p);
        }
    }
    if num_passes > 1 && s.interim_mode > 0 {
        decoded[0][..count].copy_from_slice(&interim_data[0]);
        if stereo {
            decoded[1][..count].copy_from_slice(&interim_data[1]);
        }
        p_default = p_interim;
        p_default.buf_pos = 0;
    }
    s.predictor64 = p_default;
}

fn predictor_decode_mono_3950(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize) {
    let p = &mut s.predictor64;
    let mut current_a: i32 = p.last_a[0] as i32;
    for i in 0..count {
        let a_val: i32 = decoded[0][i];
        let ia = p.buf_pos + YDELAYA;
        let aa = p.buf_pos + YADAPTCOEFFSA;
        p.buf[ia] = current_a as i64;
        p.buf[ia - 1] = (p.buf[ia] as u64).wrapping_sub(p.buf[ia - 1] as u64) as i64;
        // C predictionA is int32_t: 64-bit products summed (unsigned wrap), then truncated.
        let prediction_a: i32 = p.buf[ia].wrapping_mul(p.coeffs_a[0][0])
            .wrapping_add(p.buf[ia - 1].wrapping_mul(p.coeffs_a[0][1]))
            .wrapping_add(p.buf[ia - 2].wrapping_mul(p.coeffs_a[0][2]))
            .wrapping_add(p.buf[ia - 3].wrapping_mul(p.coeffs_a[0][3])) as i32;
        // C: currentA = A + (uint64_t)(predictionA >> 10); assigned to int32_t.
        current_a = a_val.wrapping_add(prediction_a >> 10);
        // NOTE: p->buf[YDELAYA] keeps the OLD currentA for this iteration;
        // adaptcoeffs are derived from it (not from the newly computed currentA).
        p.buf[aa] = apesign(p.buf[ia] as i32) as i64;
        p.buf[aa - 1] = apesign(p.buf[ia - 1] as i32) as i64;
        let sign = apesign(a_val) as i64;
        p.coeffs_a[0][0] = p.coeffs_a[0][0].wrapping_add(p.buf[aa].wrapping_mul(sign));
        p.coeffs_a[0][1] = p.coeffs_a[0][1].wrapping_add(p.buf[aa - 1].wrapping_mul(sign));
        p.coeffs_a[0][2] = p.coeffs_a[0][2].wrapping_add(p.buf[aa - 2].wrapping_mul(sign));
        p.coeffs_a[0][3] = p.coeffs_a[0][3].wrapping_add(p.buf[aa - 3].wrapping_mul(sign));
        predictor64_advance(p);
        // C: p->filterA[0] = currentA + (uint64_t)((int64_t)(p->filterA[0] * 31U) >> 5);
        // `p->filterA[0]` is int64_t. Note the C expression truncates filterA
        // to int32_t for the multiplication: `(int64_t)(p->filterA[0] * 31U)`
        // -- no, 31U promotes to uint64_t/int64_t, so full i64; verified by
        // oracle: full i64 filterA arithmetic matches.
        // C: p->filterA[0] = currentA + (uint64_t)((int64_t)(p->filterA[0] * 31U) >> 5);
        // with `int64_t filterA[2]`, but `p->filterA[0] * 31U` in 9.1 C is
        // evaluated with uint64_t multiply; the oracle behaves as int32_t
        // filterA (wraps each step). Use i32 wrapping to match oracle.
        let fa = current_a
            .wrapping_add((p.filter_a[0] as i32).wrapping_mul(31) >> 5);
        p.filter_a[0] = fa as i64;
        decoded[0][i] = fa;
    }
    p.last_a[0] = current_a as i64;
}

// ---- adaptive filters (3930+) ----

fn scalarproduct_and_madd(coeffs: &mut [i16], delay: &[i16], adapt: &[i16], order: usize, mul: i32) -> i32 {
    // C lossless_audiodsp scalarproduct_and_madd_int16_c, unrolled by 2:
    //   res += *v1 * *v2++; *v1++ += mul * *v3++; (twice per loop)
    // The multiply reads *v1 BEFORE the madd update of that same element.
    let mut res: u32 = 0;
    let mut i = 0usize;
    while i + 1 < order {
        res = res.wrapping_add((coeffs[i] as i16 as i32).wrapping_mul(delay[i] as i32) as u32);
        coeffs[i] = coeffs[i].wrapping_add((mul.wrapping_mul(adapt[i] as i32)) as i16);
        i += 1;
        res = res.wrapping_add((coeffs[i] as i16 as i32).wrapping_mul(delay[i] as i32) as u32);
        coeffs[i] = coeffs[i].wrapping_add((mul.wrapping_mul(adapt[i] as i32)) as i16);
        i += 1;
    }
    while i < order {
        res = res.wrapping_add((coeffs[i] as i16 as i32).wrapping_mul(delay[i] as i32) as u32);
        coeffs[i] = coeffs[i].wrapping_add((mul.wrapping_mul(adapt[i] as i32)) as i16);
        i += 1;
    }
    res as i32
}

fn do_apply_filter(s: &mut ApeState, f: &mut ApeFilter, data: &mut [i32], count: usize, fracbits: i32) {
    let order = f.order;
    let mut dbg_in = Vec::new(); if count <= 20 { dbg_in.extend_from_slice(&data[..count.min(20)]); }
    for i in 0..count {
        // C passes APESIGN(*data) as `mul` to scalarproduct_and_madd, then uses
        // APESIGN(res) for the adaptation coefficient (output sign, not input).
        let mul = apesign(data[i]);
        // delay window: f->delay - order .. f->delay (historybuffer[delay_pos-order..delay_pos])
        // adapt window: adaptcoeffs - order .. adaptcoeffs
        let d0 = f.delay_pos - order;
        let a0 = f.adapt_pos - order;
        // copy windows to satisfy borrow rules (small orders)
        let delay_w: Vec<i16> = f.historybuffer[d0..f.delay_pos].to_vec();
        let adapt_w: Vec<i16> = f.historybuffer[a0..f.adapt_pos].to_vec();
        let mut res = scalarproduct_and_madd(&mut f.coeffs, &delay_w, &adapt_w, order, mul);
        res = (((res as i64) + (1i64 << (fracbits - 1))) >> fracbits) as i32;
        res = res.wrapping_add(data[i]);
        data[i] = res;
        let clipped = res.clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        f.historybuffer[f.delay_pos] = clipped;
        f.delay_pos += 1;
        if s.fileversion < 3980 {
            f.historybuffer[f.adapt_pos] = if res == 0 { 0 } else { (((res >> 28) & 8) - 4) as i16 };
            if f.adapt_pos >= 4 {
                f.historybuffer[f.adapt_pos - 4] >>= 1;
            }
            if f.adapt_pos >= 8 {
                f.historybuffer[f.adapt_pos - 8] >>= 1;
            }
        } else {
            let absres = res.unsigned_abs();
            if absres != 0 {
                let avg = f.avg as u64;
                let t = (absres as u64 > avg * 3) as i32 + (absres as u64 > avg + avg / 3) as i32;
                f.historybuffer[f.adapt_pos] = (apesign(res) * (8 << t)) as i16;
            } else {
                f.historybuffer[f.adapt_pos] = 0;
            }
            // C: f->avg += (int)(absres - (unsigned)f->avg) / 16;
            // subtraction wraps as u32, cast to i32, then trunc-toward-zero /16.
            let diff = absres.wrapping_sub(f.avg) as i32;
            f.avg = f.avg.wrapping_add((diff / 16) as u32);
            if f.adapt_pos >= 1 {
                f.historybuffer[f.adapt_pos - 1] >>= 1;
            }
            if f.adapt_pos >= 2 {
                f.historybuffer[f.adapt_pos - 2] >>= 1;
            }
            if f.adapt_pos >= 8 {
                f.historybuffer[f.adapt_pos - 8] >>= 1;
            }
        }
        f.adapt_pos += 1;
        if f.delay_pos == HISTORY_SIZE + order * 2 {
            f.historybuffer.copy_within(f.delay_pos - order * 2..f.delay_pos, 0);
            f.delay_pos = order * 2;
            f.adapt_pos = order;
        }
    }
}

fn apply_filters(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize, stereo: bool) {
    for level in 0..APE_FILTER_LEVELS {
        let order = FILTER_ORDERS[s.fset][level];
        if order == 0 {
            break;
        }
        let fracbits = FILTER_FRACBITS[s.fset][level];
        let nch = if stereo { 2 } else { 1 };
        for ch in 0..nch {
            let mut f = std::mem::take(&mut s.filters[level][ch]);
            let mut data: Vec<i32> = decoded[ch][..count].to_vec();
            do_apply_filter(s, &mut f, &mut data, count, fracbits);
            decoded[ch][..count].copy_from_slice(&data);
            s.filters[level][ch] = f;
        }
    }
}

fn init_filters(s: &mut ApeState) {
    for level in 0..APE_FILTER_LEVELS {
        let order = FILTER_ORDERS[s.fset][level];
        if order == 0 {
            break;
        }
        // two channels of independent state (C shares one allocation with offsets;
        // zeros everywhere = same result)
        s.filters[level] = vec![ApeFilter::new(order), ApeFilter::new(order)];
        for f in s.filters[level].iter_mut() {
            f.reset();
        }
    }
}

// ---- frame decode ----

fn predictor_dispatch(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize, mono: bool) {
    if s.fileversion < 3930 {
        predictor_decode_3800(s, decoded, count, mono);
    } else if s.fileversion < 3950 {
        apply_filters(s, decoded, count, !mono);
        for i in 0..count {
            if !mono {
                let x = decoded[0][i];
                let y = decoded[1][i];
                decoded[0][i] = predictor_update_3930(&mut s.predictor, y, 0, YDELAYA);
                decoded[1][i] = predictor_update_3930(&mut s.predictor, x, 1, XDELAYA);
            } else {
                let v = decoded[0][i];
                decoded[0][i] = predictor_update_3930(&mut s.predictor, v, 0, YDELAYA);
            }
            predictor_advance(&mut s.predictor);
        }
    } else {
        apply_filters(s, decoded, count, !mono);
        if !mono {
            predictor_decode_3950(s, decoded, count);
        } else {
            predictor_decode_mono_3950(s, decoded, count);
        }
    }
}

fn unpack_frame(s: &mut ApeState, decoded: &mut [Vec<i32>], count: usize) {
    // C: if ((channels == 1) || (frameflags & APE_FRAMECODE_PSEUDO_STEREO))
    //        ape_unpack_mono else ape_unpack_stereo
    let mono = s.channels == 1 || (s.frameflags & APE_FRAMECODE_PSEUDO_STEREO) != 0;
    if mono {
        // C ape_unpack_mono: if (frameflags & APE_FRAMECODE_STEREO_SILENCE) return;
        if (s.frameflags & APE_FRAMECODE_STEREO_SILENCE) != 0 {
            return;
        }
        entropy_decode(s, decoded, count, true);
        if s.error {
            return;
        }
        predictor_dispatch(s, decoded, count, true);
        if s.channels == 2 {
            let src0: Vec<i32> = decoded[0][..count].to_vec();
            decoded[1][..count].copy_from_slice(&src0);
        }
        return;
    }
    if (s.frameflags & APE_FRAMECODE_STEREO_SILENCE) == APE_FRAMECODE_STEREO_SILENCE {
        return; // decoded stays zeroed
    }
    entropy_decode(s, decoded, count, false);
    if s.error {
        return;
    }
    predictor_dispatch(s, decoded, count, false);
    // stereo decorrelate: left = R - (unsigned)(L/2); right = left + (unsigned)L
    for i in 0..count {
        let l = decoded[0][i];
        let r = decoded[1][i];
        let left = r.wrapping_sub(l / 2);
        let right = left.wrapping_add(l);
        decoded[0][i] = left;
        decoded[1][i] = right;
    }
}

pub struct ApeDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    state: ApeState,
    pending: Vec<u8>,
}

impl Default for ApeDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ApeDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            state: ApeState::new(),
            pending: Vec::new(),
        }
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<Vec<AVFrame>, i32> {
        let s = &mut self.state;
        let mut frames = Vec::new();
        let mut data_all: Vec<u8> = Vec::with_capacity(self.pending.len() + pkt.len());
        data_all.extend_from_slice(&self.pending);
        data_all.extend_from_slice(pkt);
        self.pending.clear();

        if s.samples == 0 {
            if data_all.is_empty() {
                return Ok(frames);
            }
            if data_all.len() < 8 {
                return Err(AVERROR_INVALIDDATA);
            }
            let mut buf_size = data_all.len() & !3;
            if s.fileversion < 3950 {
                buf_size += 2;
            }
            let mut data = vec![0u8; buf_size];
            let ncopy = buf_size.min(data_all.len());
            data[..ncopy].copy_from_slice(&data_all[..ncopy]);
            for w in data.chunks_exact_mut(4) {
                w.swap(0, 3);
                w.swap(1, 2);
            }
            // C: memset(s->data + (buf_size & ~3), 0, buf_size & 3);
            let tail = buf_size & 3;
            if tail != 0 {
                let start = buf_size & !3;
                for b in data[start..start + tail].iter_mut() {
                    *b = 0;
                }
            }
            let nblocks = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as i32;
            let offset = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
            s.data = data;
            // C: !nblocks || nblocks > INT_MAX / 2 / sizeof(int32_t) - 8 ||
            //    (fileversion < 3930 && nblocks > 73728)
            if nblocks <= 0
                || nblocks > (i32::MAX / 2 / 4 - 8)
                || (s.fileversion < 3930 && nblocks > 73728)
            {
                s.samples = 0;
                s.data.clear();
                return Err(AVERROR_INVALIDDATA);
            }
            s.init_predictor();
            init_filters(s);
            if s.fileversion >= 3900 {
                if offset > 3 {
                    s.samples = 0;
                    s.data.clear();
                    return Err(AVERROR_INVALIDDATA);
                }
                if s.data.len().saturating_sub(8) < offset {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame_data = s.data.clone();
                s.init_entropy(&frame_data, 8 + offset)?;
            } else {
                // gb over data[8..], skip offset first (C order), then init_entropy reads CRC
                s.gb_data = s.data[8..].to_vec();
                s.gb_bitpos = if s.fileversion > 3800 {
                    (offset as i32) * 8
                } else {
                    offset as i32
                };
                let frame_data = s.data.clone();
                s.init_entropy(&frame_data, 8)?;
            }
            s.samples = nblocks;
            s.error = false;
        }
        if s.data.is_empty() {
            return Ok(frames);
        }
        // C decode_frame is called repeatedly for the same packet until all
        // `s->samples` have been emitted in blocks of blocks_per_loop.
        while s.samples > 0 {
            let mut blockstodecode = s.blocks_per_loop.min(s.samples);
            if s.fileversion < 3930 {
                blockstodecode = s.samples;
            }
            let channels = s.channels as usize;
            let mut decoded: Vec<Vec<i32>> = vec![vec![0; blockstodecode as usize + 16]; MAX_CHANNELS];
            unpack_frame(s, &mut decoded, blockstodecode as usize);
            if s.error {
                s.samples = 0;
                s.data.clear();
                s.gb_data.clear();
                return Err(AVERROR_INVALIDDATA);
            }
            let mut frame = AVFrame::new();
            frame.channels = s.channels;
            frame.sample_rate = s.sample_rate;
            frame.nb_samples = blockstodecode;
            frame.width = blockstodecode;
            frame.height = blockstodecode;
            match s.bps {
                8 => {
                    frame.format = av_get_sample_fmt("u8p");
                    for ch in 0..channels {
                        let bytes: Vec<u8> = decoded[ch][..blockstodecode as usize]
                            .iter().map(|v| ((*v as u32).wrapping_add(0x80) & 0xFF) as u8).collect();
                        frame.linesize[ch] = bytes.len() as i32;
                        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    }
                }
                24 => {
                    frame.format = av_get_sample_fmt("s32p");
                    for ch in 0..channels {
                        let bytes: Vec<u8> = decoded[ch][..blockstodecode as usize]
                            .iter().flat_map(|v| (*v).wrapping_mul(256).to_le_bytes()).collect();
                        frame.linesize[ch] = bytes.len() as i32;
                        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    }
                }
                _ => {
                    frame.format = av_get_sample_fmt("s16p");
                    for ch in 0..channels {
                        let bytes: Vec<u8> = decoded[ch][..blockstodecode as usize]
                            .iter().flat_map(|v| (*v as i16).to_le_bytes()).collect();
                        frame.linesize[ch] = bytes.len() as i32;
                        frame.buf[ch] = Some(AVBuffer::from_bytes(&bytes));
                    }
                }
            }
            s.samples -= blockstodecode;
            frames.push(frame);
        }
        s.data.clear();
        s.gb_data.clear();
        Ok(frames)
    }
}

impl Decoder for ApeDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let s = &mut self.state;
        if par.extradata.len() != 6 {
            return Err(-22); // EINVAL
        }
        s.channels = par.ch_layout.nb_channels.max(1);
        if s.channels > 2 {
            return Err(-22);
        }
        s.sample_rate = if par.sample_rate > 0 { par.sample_rate } else { 44100 };
        s.bps = par.bits_per_coded_sample;
        s.interim_mode = match s.bps {
            8 | 16 => 0,
            24 => -1,
            _ => return Err(-95), // PATCHWELCOME-ish
        };
        let e = &par.extradata;
        s.fileversion = i16::from_le_bytes([e[0], e[1]]) as i32;
        s.compression_level = i16::from_le_bytes([e[2], e[3]]) as i32;
        s.flags = i16::from_le_bytes([e[4], e[5]]) as i32;
        if s.compression_level % 1000 != 0
            || s.compression_level > LEVEL_INSANE
            || s.compression_level == 0
            || (s.fileversion < 3930 && s.compression_level == LEVEL_INSANE)
        {
            return Err(AVERROR_INVALIDDATA);
        }
        s.fset = (s.compression_level / 1000 - 1) as usize;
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
                // APE may split a frame across packets; C decoder consumes whole
                // packets and returns frames incrementally. Mirror: buffer all,
                // decode while a full frame's samples are available.
                let frames = self.decode_packet(pkt.data())?;
                for f in frames {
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
                if self.flushed { Err(AVERROR_EOF) } else { Err(AVERROR_EAGAIN) }
            }
        }
    }
    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
        self.pending.clear();
        self.state.samples = 0;
        self.state.data.clear();
    }
    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_APE
    }
    fn name(&self) -> &'static str {
        "ape"
    }
}
