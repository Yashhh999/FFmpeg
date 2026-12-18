//! MS Expression Encoder Screen (`mts2`) decoder - literal port of
//! `libavcodec/mss4.c`, together with the `mss34dsp` helpers it calls
//! (`ff_mss34_gen_quant_mat`, `ff_mss34_dct_put`).
//!
//! The bitstream is a sequence of 16x16 macroblocks: each one is a skip,
//! DCT or vector-quantised image block. DCT blocks are coded as YUV420 and
//! expanded into a YUV444 picture (chroma is doubled both ways), image
//! blocks are coded per component with a small adaptive vector cache. The
//! decoder keeps the picture between packets, so P frames patch the previous
//! output in place exactly like the C context (`ff_reget_buffer`).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::VlcTable;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MTS2;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV444P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const HEADER_SIZE: usize = 8;

const INTRA_FRAME: i32 = 0;
const SKIP_FRAME: i32 = 2;

const SKIP_BLOCK: i32 = 0;
const DCT_BLOCK: i32 = 1;
const IMAGE_BLOCK: i32 = 2;

const LEFT: usize = 0;
const TOP_LEFT: usize = 1;
const TOP: usize = 2;

/// `ff_zigzag_direct` (libavcodec/mathtables.c).
const ZZIGZAG_DIRECT: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const MSS4_DC_VLC_LENS: [[u8; 16]; 2] = [
    [0, 1, 5, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 3, 1, 1, 1, 1, 1, 1, 1, 2, 0, 0, 0, 0, 0, 0],
];

const VEC_LEN_SYMS: [[u8; 4]; 2] = [[4, 2, 3, 1], [4, 1, 2, 3]];

const MSS4_VEC_ENTRY_VLC_LENS: [[u8; 16]; 2] = [
    [0, 2, 2, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 5, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
];

const MSS4_VEC_ENTRY_VLC_SYMS: [[i32; 9]; 2] =
    [[0, 7, 6, 5, 8, 4, 3, 1, 2], [0, 2, 3, 4, 5, 6, 7, 1, 8]];

/// `ff_mjpeg_bits_ac_luminance` (jpegtabs.h), element 0 unused.
const MJPEG_BITS_AC_LUMINANCE: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
/// `ff_mjpeg_val_ac_luminance`.
const MJPEG_VAL_AC_LUMINANCE: [i32; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
/// `ff_mjpeg_bits_ac_chrominance`.
const MJPEG_BITS_AC_CHROMINANCE: [u8; 17] = [0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
/// `ff_mjpeg_val_ac_chrominance`.
const MJPEG_VAL_AC_CHROMINANCE: [i32; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// `ff_mjpeg_std_luminance_quant_tbl` (jpegquanttables.c).
const STD_LUMINANCE_QUANT: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
/// `ff_mjpeg_std_chrominance_quant_tbl`.
const STD_CHROMINANCE_QUANT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

fn av_clip_uint8(a: i32) -> u8 {
    if a < 0 {
        0
    } else if a > 255 {
        255
    } else {
        a as u8
    }
}

/// `ff_mss34_gen_quant_mat()`.
fn gen_quant_mat(qmat: &mut [u16; 64], quality: i32, luma: bool) {
    let qsrc = if luma {
        &STD_LUMINANCE_QUANT
    } else {
        &STD_CHROMINANCE_QUANT
    };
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

/// The `DCT_TEMPLATE` macro: all arithmetic is on `unsigned` in C, so it is
/// reproduced with wrapping `u32` operations and reinterpreted as `i32`
/// before the arithmetic right shift.
fn dct_template(blk: &mut [i32], step: usize, sop_row: bool, shift: u32) {
    let b = |i: usize| blk[i * step] as u32;
    let t0 = 39409u32
        .wrapping_neg()
        .wrapping_mul(b(7))
        .wrapping_sub(58980u32.wrapping_mul(b(1)));
    let t1 = 39410u32
        .wrapping_mul(b(1))
        .wrapping_sub(58980u32.wrapping_mul(b(7)));
    let t2 = 33410u32
        .wrapping_neg()
        .wrapping_mul(b(5))
        .wrapping_sub(167963u32.wrapping_mul(b(3)));
    let t3 = 33410u32
        .wrapping_mul(b(3))
        .wrapping_sub(167963u32.wrapping_mul(b(5)));
    let t4 = b(3).wrapping_add(b(7));
    let t5 = b(1).wrapping_add(b(5));
    let t6 = 77062u32
        .wrapping_mul(t4)
        .wrapping_add(51491u32.wrapping_mul(t5));
    let t7 = 77062u32
        .wrapping_mul(t5)
        .wrapping_sub(51491u32.wrapping_mul(t4));
    let t8 = 35470u32
        .wrapping_mul(b(2))
        .wrapping_sub(85623u32.wrapping_mul(b(6)));
    let t9 = 35470u32
        .wrapping_mul(b(6))
        .wrapping_add(85623u32.wrapping_mul(b(2)));
    let sop = |a: u32| {
        if sop_row {
            a.wrapping_mul(1 << 16).wrapping_add(0x2000)
        } else {
            a.wrapping_add(32).wrapping_mul(1 << 16)
        }
    };
    let ta = sop(b(0).wrapping_sub(b(4)));
    let tb = sop(b(0).wrapping_add(b(4)));

    let mut out = [0i32; 8];
    out[0] = (t1.wrapping_add(t6).wrapping_add(t9).wrapping_add(tb) as i32) >> shift;
    out[1] = (t3.wrapping_add(t7).wrapping_add(t8).wrapping_add(ta) as i32) >> shift;
    out[2] = (t2.wrapping_add(t6).wrapping_sub(t8).wrapping_add(ta) as i32) >> shift;
    out[3] = (t0.wrapping_add(t7).wrapping_sub(t9).wrapping_add(tb) as i32) >> shift;
    out[4] = (t0
        .wrapping_add(t7)
        .wrapping_neg()
        .wrapping_sub(t9)
        .wrapping_add(tb) as i32)
        >> shift;
    out[5] = (t2
        .wrapping_add(t6)
        .wrapping_neg()
        .wrapping_sub(t8)
        .wrapping_add(ta) as i32)
        >> shift;
    out[6] = (t3
        .wrapping_add(t7)
        .wrapping_neg()
        .wrapping_add(t8)
        .wrapping_add(ta) as i32)
        >> shift;
    out[7] = (t1
        .wrapping_add(t6)
        .wrapping_neg()
        .wrapping_add(t9)
        .wrapping_add(tb) as i32)
        >> shift;
    for i in 0..8 {
        blk[i * step] = out[i];
    }
}

/// `ff_mss34_dct_put()`.
fn mss34_dct_put(dst: &mut [u8], stride: usize, block: &mut [i32; 64]) {
    for i in 0..8 {
        dct_template(&mut block[i * 8..], 1, true, 13);
    }
    for i in 0..8 {
        dct_template(&mut block[i..], 8, false, 22);
    }
    for j in 0..8 {
        for i in 0..8 {
            let v = block[j * 8 + i].wrapping_add(128);
            if let Some(s) = dst.get_mut(j * stride + i) {
                *s = av_clip_uint8(v);
            }
        }
    }
}

/// `mss4_init_vlc()`: flatten the length histogram and build a table with
/// first-level bits capped at 9.
fn init_vlc(lens: &[u8], syms: Option<&[i32]>) -> VlcTable {
    let mut flat: Vec<i8> = Vec::new();
    for (i, &n) in lens.iter().enumerate() {
        for _ in 0..n {
            flat.push((i + 1) as i8);
        }
    }
    let nb_bits = flat.last().map_or(1, |&l| (l as i32).min(9));
    VlcTable::init_from_lengths(nb_bits, &flat, syms, 0).expect("static MSS4 VLC table")
}

/// `get_coeff_bits()`: signed magnitude with the leading implicit bit.
fn get_coeff_bits(gb: &mut GetBitContext, nbits: i32) -> i32 {
    if nbits <= 0 {
        // nbits == 0 is the C fast path; negative values come from a failed
        // VLC lookup (C would invoke get_bits with a negative length).
        return 0;
    }
    let val = gb.get_bits(nbits) as i32;
    if val < (1 << (nbits - 1)) {
        val - ((1 << nbits) - 1)
    } else {
        val
    }
}

/// `get_coeff()`.
fn get_coeff(gb: &mut GetBitContext, vlc: &VlcTable, _nb_bits: i32, max_depth: i32) -> i32 {
    let val = vlc.get_vlc2(gb, max_depth);
    get_coeff_bits(gb, val)
}

/// `get_unary(gb, stop, len)`.
fn get_unary(gb: &mut GetBitContext, stop: u32, len: i32) -> i32 {
    let mut i = 0;
    while i < len && gb.get_bits1() != stop {
        i += 1;
    }
    i
}

/// `decode012()`.
fn decode012(gb: &mut GetBitContext) -> i32 {
    let n = gb.get_bits1();
    if n == 0 {
        return 0;
    }
    gb.get_bits1() as i32 + 1
}

/// One `VLC` plus the `bits` used for its first-level lookup.
#[derive(Debug)]
struct Vlc {
    table: VlcTable,
    bits: i32,
}

impl Vlc {
    fn new(lens: &[u8], syms: Option<&[i32]>) -> Self {
        let table = init_vlc(lens, syms);
        let bits = table.bits();
        Self { table, bits }
    }

    fn get_coeff(&self, gb: &mut GetBitContext, max_depth: i32) -> i32 {
        get_coeff(gb, &self.table, self.bits, max_depth)
    }
}

/// `MSS4Context`.
pub struct Mss4Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,

    width: i32,
    height: i32,
    stride: usize,
    plane_height: usize,
    pic: [Vec<u8>; 3],

    block: [i32; 64],
    imgbuf: [[u8; 16 * 16]; 3],

    quality: i32,
    quant_mat: [[u16; 64]; 2],

    prev_dc: [Vec<i32>; 3],
    dc_stride: [usize; 3],
    dc_cache: [[i32; 4]; 4],

    prev_vec: [[i32; 4]; 3],

    dc_vlc: [Vlc; 2],
    ac_vlc: [Vlc; 2],
    vec_entry_vlc: [Vlc; 2],
}

impl Default for Mss4Decoder {
    fn default() -> Self {
        let dc_vlc = [
            Vlc::new(&MSS4_DC_VLC_LENS[0], None),
            Vlc::new(&MSS4_DC_VLC_LENS[1], None),
        ];
        let ac_vlc = [
            Vlc::new(&MJPEG_BITS_AC_LUMINANCE[1..], Some(&MJPEG_VAL_AC_LUMINANCE)),
            Vlc::new(
                &MJPEG_BITS_AC_CHROMINANCE[1..],
                Some(&MJPEG_VAL_AC_CHROMINANCE),
            ),
        ];
        let vec_entry_vlc = [
            Vlc::new(
                &MSS4_VEC_ENTRY_VLC_LENS[0],
                Some(&MSS4_VEC_ENTRY_VLC_SYMS[0]),
            ),
            Vlc::new(
                &MSS4_VEC_ENTRY_VLC_LENS[1],
                Some(&MSS4_VEC_ENTRY_VLC_SYMS[1]),
            ),
        ];
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            stride: 0,
            plane_height: 0,
            pic: [Vec::new(), Vec::new(), Vec::new()],
            block: [0; 64],
            imgbuf: [[0; 256]; 3],
            quality: 0,
            quant_mat: [[0; 64]; 2],
            prev_dc: [Vec::new(), Vec::new(), Vec::new()],
            dc_stride: [0; 3],
            dc_cache: [[0; 4]; 4],
            prev_vec: [[0; 4]; 3],
            dc_vlc,
            ac_vlc,
            vec_entry_vlc,
        }
    }
}

impl Mss4Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `mss4_decode_dct()`.
    fn decode_dct(
        gb: &mut GetBitContext,
        dc_vlc: &Vlc,
        ac_vlc: &Vlc,
        block: &mut [i32; 64],
        dc_cache: &mut [i32; 4],
        bx: usize,
        by: usize,
        quant_mat: &[u16; 64],
    ) -> i32 {
        let mut pos = 1usize;
        *block = [0i32; 64];

        let mut dc = dc_vlc.get_coeff(gb, 2);
        if by != 0 {
            if bx != 0 {
                let l = dc_cache[LEFT];
                let tl = dc_cache[TOP_LEFT];
                let t = dc_cache[TOP];
                if t.wrapping_sub(tl).unsigned_abs() <= l.wrapping_sub(tl).unsigned_abs() {
                    dc = dc.wrapping_add(l);
                } else {
                    dc = dc.wrapping_add(t);
                }
            } else {
                dc = dc.wrapping_add(dc_cache[TOP]);
            }
        } else if bx != 0 {
            dc = dc.wrapping_add(dc_cache[LEFT]);
        }
        dc_cache[LEFT] = dc;
        block[0] = dc.wrapping_mul(quant_mat[0] as i32);

        while pos < 64 {
            let val = ac_vlc.table.get_vlc2(gb, 2);
            if val == 0 {
                return 0;
            }
            if val == -1 {
                return -1;
            }
            if val == 0xF0 {
                pos += 16;
                continue;
            }
            let skip = (val >> 4) as usize;
            let val = get_coeff_bits(gb, val & 0xF);
            pos += skip;
            if pos >= 64 {
                return -1;
            }
            let zz_pos = ZZIGZAG_DIRECT[pos];
            block[zz_pos] = val.wrapping_mul(quant_mat[zz_pos] as i32);
            pos += 1;
        }
        if pos == 64 { 0 } else { -1 }
    }

    /// `mss4_decode_dct_block()`.
    fn decode_dct_block(
        &mut self,
        gb: &mut GetBitContext,
        dst_off: &[usize; 3],
        mb_x: usize,
        mb_y: usize,
    ) -> Result<(), i32> {
        for j in 0..2 {
            for i in 0..2 {
                let xpos = mb_x * 2 + i;
                self.dc_cache[j][TOP_LEFT] = self.dc_cache[j][TOP];
                self.dc_cache[j][TOP] = self.prev_dc[0][mb_x * 2 + i];
                let ret = Self::decode_dct(
                    gb,
                    &self.dc_vlc[0],
                    &self.ac_vlc[0],
                    &mut self.block,
                    &mut self.dc_cache[j],
                    xpos,
                    mb_y * 2 + j,
                    &self.quant_mat[0],
                );
                if ret != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.prev_dc[0][mb_x * 2 + i] = self.dc_cache[j][LEFT];

                let stride = self.stride;
                let off = dst_off[0] + j * 8 * stride + xpos * 8;
                let mut block = self.block;
                if off < self.pic[0].len() {
                    let end = (off + 8 * stride).min(self.pic[0].len());
                    mss34_dct_put(&mut self.pic[0][off..end], stride, &mut block);
                }
            }
        }

        for i in 1..3 {
            self.dc_cache[i + 1][TOP_LEFT] = self.dc_cache[i + 1][TOP];
            self.dc_cache[i + 1][TOP] = self.prev_dc[i][mb_x];
            let ret = Self::decode_dct(
                gb,
                &self.dc_vlc[1],
                &self.ac_vlc[1],
                &mut self.block,
                &mut self.dc_cache[i + 1],
                mb_x,
                mb_y,
                &self.quant_mat[1],
            );
            if ret != 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.prev_dc[i][mb_x] = self.dc_cache[i + 1][LEFT];

            let mut block = self.block;
            mss34_dct_put(&mut self.imgbuf[i], 8, &mut block);
            let stride = self.stride;
            let mut off = dst_off[i] + mb_x * 16;
            for j in 0..16 {
                for k in 0..8 {
                    let v = (self.imgbuf[i][k + (j & !1) * 4] as u16) * 0x101;
                    if off + k * 2 + 1 < self.pic[i].len() {
                        self.pic[i][off + k * 2] = v as u8;
                        self.pic[i][off + k * 2 + 1] = (v >> 8) as u8;
                    }
                }
                off += stride;
            }
        }

        Ok(())
    }

    /// `read_vec_pos()`.
    fn read_vec_pos(
        gb: &mut GetBitContext,
        vec_pos: &mut [i32; 3],
        sel_flag: &[bool; 3],
        sel_len: &[i32; 3],
        prev: &[i32; 3],
    ) {
        let mut y_flag = 0;
        for i in (0..3).rev() {
            if !sel_flag[i] {
                vec_pos[i] = 0;
                continue;
            }
            if (i == 0 && y_flag == 0) || gb.get_bits1() != 0 {
                if sel_len[i] > 0 {
                    let pval = prev[i];
                    vec_pos[i] = gb.get_bits(sel_len[i]) as i32;
                    if vec_pos[i] >= pval {
                        vec_pos[i] += 1;
                    }
                } else {
                    vec_pos[i] = i32::from(prev[i] == 0);
                }
                y_flag = 1;
            } else {
                vec_pos[i] = prev[i];
            }
        }
    }

    /// `get_value_cached()`.
    fn get_value_cached(
        gb: &mut GetBitContext,
        vec_pos: i32,
        vec: &[u8; 4],
        vec_size: i32,
        component: usize,
        shift: i32,
        prev: &mut [i32; 3],
    ) -> i32 {
        if vec_pos < vec_size && vec_pos >= 0 {
            return i32::from(vec[vec_pos as usize]);
        }
        if gb.get_bits1() == 0 {
            return prev[component];
        }
        prev[component] = (gb.get_bits(8 - shift) as i32) << shift;
        prev[component]
    }

    /// `mss4_decode_image_block()`.
    fn decode_image_block(&mut self, gb: &mut GetBitContext, dst_off: &[usize; 3], mb_x: usize) {
        let mut vec = [[0u8; 4]; 3];
        let mut vec_len = [0i32; 3];
        let mut sel_len = [0i32; 3];
        let mut sel_flag = [false; 3];
        let mut prev_vec1: i32 = 0;
        let mut prev_split: i32 = 0;
        let mut vals = [0i32; 3];
        let mut prev_pix = [0i32; 3];
        let mut prev_mode = [0i32; 16];
        let mut pos = [0usize; 3];

        let val_shift = if self.quality == 100 { 0 } else { 2 };

        for i in 0..3 {
            let sym = get_unary(gb, 0, 3) as usize;
            vec_len[i] = i32::from(VEC_LEN_SYMS[usize::from(i != 0)][sym.min(3)]);
            for j in 0..vec_len[i] as usize {
                let mut v = self.vec_entry_vlc[usize::from(i != 0)].get_coeff(gb, 1);
                v = v.wrapping_add(self.prev_vec[i][j]);
                vec[i][j] = v as u8;
                // `vec` is uint8_t in C, so the table stores the truncated value.
                self.prev_vec[i][j] = i32::from(vec[i][j]);
            }
            sel_flag[i] = vec_len[i] > 1;
            sel_len[i] = if vec_len[i] > 2 { vec_len[i] - 2 } else { 0 };
        }

        for _j in 0..16 {
            if gb.get_bits1() != 0 {
                let mut split = 0i32;
                let mode;
                if gb.get_bits1() != 0 {
                    prev_mode[0] = 0;
                    vals = [0; 3];
                    mode = 2;
                } else {
                    mode = gb.get_bits1() as i32;
                    if mode != 0 {
                        split = gb.get_bits(4) as i32;
                    }
                }
                for i in 0..16 {
                    if mode <= 1 {
                        vals[0] = prev_mode[i] & 7;
                        vals[1] = (prev_mode[i] >> 3) & 7;
                        vals[2] = prev_mode[i] >> 6;
                        if mode == 1 && i as i32 == split {
                            let prev = vals;
                            Self::read_vec_pos(gb, &mut vals, &sel_flag, &sel_len, &prev);
                        }
                    } else if gb.get_bits1() != 0 {
                        let prev = vals;
                        Self::read_vec_pos(gb, &mut vals, &sel_flag, &sel_len, &prev);
                    }
                    for k in 0..3 {
                        let v = Self::get_value_cached(
                            gb,
                            vals[k],
                            &vec[k],
                            vec_len[k],
                            k,
                            val_shift,
                            &mut prev_pix,
                        );
                        if let Some(s) = self.imgbuf[k].get_mut(pos[k]) {
                            *s = v as u8;
                        }
                        pos[k] += 1;
                    }
                    prev_mode[i] = mkval(&vals);
                }
            } else {
                let split;
                if gb.get_bits1() != 0 {
                    let mut s = gb.get_bits(4) as i32;
                    if s >= prev_split {
                        s += 1;
                    }
                    prev_split = s;
                    split = s;
                } else {
                    split = prev_split;
                }
                if split != 0 {
                    vals[0] = prev_mode[0] & 7;
                    vals[1] = (prev_mode[0] >> 3) & 7;
                    vals[2] = prev_mode[0] >> 6;
                    for i in 0..3 {
                        for k in 0..split as usize {
                            let v = Self::get_value_cached(
                                gb,
                                vals[i],
                                &vec[i],
                                vec_len[i],
                                i,
                                val_shift,
                                &mut prev_pix,
                            );
                            if let Some(s) = self.imgbuf[i].get_mut(pos[i]) {
                                *s = v as u8;
                            }
                            pos[i] += 1;
                            prev_mode[k] = mkval(&vals);
                        }
                    }
                }

                if split != 16 {
                    vals[0] = prev_vec1 & 7;
                    vals[1] = (prev_vec1 >> 3) & 7;
                    vals[2] = prev_vec1 >> 6;
                    if gb.get_bits1() != 0 {
                        let prev = vals;
                        Self::read_vec_pos(gb, &mut vals, &sel_flag, &sel_len, &prev);
                        prev_vec1 = mkval(&vals);
                    }
                    for i in 0..3 {
                        for k in 0..(16 - split) as usize {
                            let v = Self::get_value_cached(
                                gb,
                                vals[i],
                                &vec[i],
                                vec_len[i],
                                i,
                                val_shift,
                                &mut prev_pix,
                            );
                            if let Some(s) = self.imgbuf[i].get_mut(pos[i]) {
                                *s = v as u8;
                            }
                            pos[i] += 1;
                            prev_mode[split as usize + k] = mkval(&vals);
                        }
                    }
                }
            }
        }

        let stride = self.stride;
        for i in 0..3 {
            let mut off = dst_off[i] + mb_x * 16;
            for j in 0..16 {
                let src = &self.imgbuf[i][j * 16..j * 16 + 16];
                let end = (off + 16).min(self.pic[i].len());
                if off < end {
                    self.pic[i][off..end].copy_from_slice(&src[..end - off]);
                }
                off += stride;
            }
        }
    }

    /// `mss4_update_dc_cache()`.
    fn update_dc_cache(&mut self, mb_x: usize) {
        self.dc_cache[0][TOP] = self.prev_dc[0][mb_x * 2 + 1];
        self.dc_cache[0][LEFT] = 0;
        self.dc_cache[1][TOP] = 0;
        self.dc_cache[1][LEFT] = 0;
        for i in 0..2 {
            self.prev_dc[0][mb_x * 2 + i] = 0;
        }
        for i in 1..3 {
            self.dc_cache[i + 1][TOP] = self.prev_dc[i][mb_x];
            self.dc_cache[i + 1][LEFT] = 0;
            self.prev_dc[i][mb_x] = 0;
        }
    }

    fn make_frame(&self, pict_type: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.format = AV_PIX_FMT_YUV444P;
        f.width = self.width;
        f.height = self.height;
        for i in 0..3 {
            f.linesize[i] = self.stride as i32;
            f.buf[i] = Some(AVBuffer::from_bytes(&self.pic[i]));
        }
        f.pict_type = pict_type;
        f
    }

    fn decode_packet(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = u16::from_be_bytes([data[0], data[1]]) as i32;
        let height = u16::from_be_bytes([data[2], data[3]]) as i32;
        let quality = data[6] as i32;
        let frame_type = data[7] as i32;

        if width > self.width || height != self.height {
            return Err(AVERROR_INVALIDDATA);
        }
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        if !(1..=100).contains(&quality) {
            return Err(AVERROR_INVALIDDATA);
        }
        if (frame_type & !3) != 0 || frame_type == 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mb_width = ((width + 15) & !15) >> 4;
        let mb_height = ((height + 15) & !15) >> 4;
        if frame_type != SKIP_FRAME
            && 8 * data.len() < 8 * HEADER_SIZE + (mb_width * mb_height) as usize
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if frame_type != SKIP_FRAME && data.len() == HEADER_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let pict_type = if frame_type == INTRA_FRAME { 1 } else { 2 };
        if frame_type == SKIP_FRAME {
            return Ok(Some(self.make_frame(pict_type)));
        }

        if self.quality != quality {
            self.quality = quality;
            for i in 0..2 {
                gen_quant_mat(&mut self.quant_mat[i], quality, i == 0);
            }
        }

        let mut gb = GetBitContext::init_get_bits(&data[HEADER_SIZE..]);
        let mut dst_off = [0usize; 3];
        self.prev_vec = [[0; 4]; 3];
        for y in 0..mb_height as usize {
            self.dc_cache = [[0; 4]; 4];
            for x in 0..mb_width as usize {
                let blk_type = decode012(&mut gb);
                match blk_type {
                    DCT_BLOCK => self.decode_dct_block(&mut gb, &dst_off, x, y)?,
                    IMAGE_BLOCK => self.decode_image_block(&mut gb, &dst_off, x),
                    SKIP_BLOCK => {
                        if frame_type == INTRA_FRAME {
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                    _ => {}
                }
                if blk_type != DCT_BLOCK {
                    self.update_dc_cache(x);
                }
            }
            for i in 0..3 {
                dst_off[i] += self.stride * 16;
            }
        }

        Ok(Some(self.make_frame(pict_type)))
    }
}

fn mkval(vals: &[i32; 3]) -> i32 {
    vals[0] | (vals[1] << 3) | (vals[2] << 6)
}

impl Decoder for Mss4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        let w = par.width;
        let h = par.height;
        if w <= 0 || h <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        let aw = w as usize;
        let ah = h as usize;
        // av_image_check_size-style guard against absurd allocations.
        if aw > (1 << 16) || ah > (1 << 16) || aw * ah > (1 << 28) {
            return Err(AVERROR_INVALIDDATA);
        }
        let stride = (aw + 15) & !15;
        let plane_height = (ah + 15) & !15;
        self.width = w;
        self.height = h;
        self.stride = stride;
        self.plane_height = plane_height;
        for i in 0..3 {
            self.pic[i] = vec![0u8; stride * plane_height];
            self.dc_stride[i] = ((aw + 15) & !15) >> (2 + u32::from(i != 0));
            self.prev_dc[i] = vec![0i32; self.dc_stride[i]];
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
                if let Some(frame) = self.decode_packet(pkt.data())? {
                    self.queue.push_back(frame);
                }
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<AVFrame, i32> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(AVERROR_EOF),
            None => Err(AVERROR_EAGAIN),
        }
    }

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MTS2
    }

    fn name(&self) -> &'static str {
        "mts2"
    }
}
