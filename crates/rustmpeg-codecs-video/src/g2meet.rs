//! Go2Meeting / Go2Webinar decoder - literal port of `libavcodec/g2meet.c`
//! together with the ELS entropy decoder (`libavcodec/elsdec.c`) and the
//! 8-bit simple IDCT (`libavcodec/simple_idct_template.c`) it depends on.
//!
//! Output is packed RGB24. Two compressed tile encodings are supported:
//! ePIC (an ELS-coded predictive coder optionally refined by headerless
//! JPEG blocks) and Kempf (zlib + palette + headerless JPEG).

use crate::jpeg_tables::{AC_CHR_VAL, AC_LUM_VAL, DC_VAL, ZIGZAG};
use rustmpeg_bitstream::inflate::inflate_zlib;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_G2M;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB24;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME};
use std::collections::VecDeque;

const EPIC_PIX_STACK_SIZE: usize = 1024;
const EPIC_PIX_STACK_MAX: usize = EPIC_PIX_STACK_SIZE - 1;
const EPIC_HASH_SIZE: usize = 256;

const DISPLAY_INFO: u32 = 0xC8;
const TILE_DATA: u32 = 0xC9;
const CURSOR_POS: u32 = 0xCA;
const CURSOR_SHAPE: u32 = 0xCB;
const CHUNK_CC: u32 = 0xCC;
const CHUNK_CD: u32 = 0xCD;

const COMPR_EPIC_J_B: i32 = 2;
const COMPR_KEMPF_J_B: i32 = 3;

const R_SHIFT: u32 = 16;
const G_SHIFT: u32 = 8;
const B_SHIFT: u32 = 0;

// These tables are already permuted according to ff_zigzag_direct.
const LUMA_QUANT: [u8; 64] = [
    8, 6, 6, 7, 6, 5, 8, 7, 7, 7, 9, 9, 8, 10, 12, 20, 13, 12, 11, 11, 12, 25, 18, 19, 15, 20, 29, 26, 31, 30, 29, 26,
    28, 28, 32, 36, 46, 39, 32, 34, 44, 35, 28, 28, 40, 55, 41, 44, 48, 49, 52, 52, 52, 31, 39, 57, 61, 56, 50, 60, 46, 51,
    52, 50,
];
const CHROMA_QUANT: [u8; 64] = [
    9, 9, 9, 12, 11, 12, 24, 13, 13, 24, 50, 33, 28, 33, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
    50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50, 50,
    50, 50, 50,
];

#[inline]
fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

// libavcodec/jpegtabs.h (17 entries, index 0 unused)
const BITS_DC_LUMINANCE: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const BITS_DC_CHROMINANCE: [u8; 17] = [0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const BITS_AC_LUMINANCE: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const BITS_AC_CHROMINANCE: [u8; 17] = [0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];

// ---------------------------------------------------------------- ELS coder

#[derive(Clone, Copy)]
struct Ladder {
    amps: i8,
    alps: i8,
    next0: u8,
    next1: u8,
}

const LADDER: [Ladder; 174] = [
    Ladder { amps: -6, alps: -5, next0: 2, next1: 1 },
    Ladder { amps: -2, alps: -12, next0: 3, next1: 6 },
    Ladder { amps: -2, alps: -12, next0: 4, next1: 6 },
    Ladder { amps: -1, alps: -16, next0: 7, next1: 5 },
    Ladder { amps: -1, alps: -16, next0: 8, next1: 10 },
    Ladder { amps: -5, alps: -6, next0: 11, next1: 9 },
    Ladder { amps: -6, alps: -5, next0: 10, next1: 5 },
    Ladder { amps: -1, alps: -18, next0: 13, next1: 11 },
    Ladder { amps: -1, alps: -18, next0: 12, next1: 14 },
    Ladder { amps: -6, alps: -5, next0: 15, next1: 18 },
    Ladder { amps: -5, alps: -6, next0: 14, next1: 9 },
    Ladder { amps: -3, alps: -8, next0: 17, next1: 15 },
    Ladder { amps: -1, alps: -20, next0: 20, next1: 16 },
    Ladder { amps: -1, alps: -20, next0: 23, next1: 17 },
    Ladder { amps: -3, alps: -8, next0: 16, next1: 18 },
    Ladder { amps: -5, alps: -6, next0: 19, next1: 26 },
    Ladder { amps: -3, alps: -9, next0: 22, next1: 24 },
    Ladder { amps: -3, alps: -9, next0: 21, next1: 19 },
    Ladder { amps: -5, alps: -6, next0: 24, next1: 26 },
    Ladder { amps: -4, alps: -7, next0: 27, next1: 25 },
    Ladder { amps: -1, alps: -22, next0: 34, next1: 28 },
    Ladder { amps: -2, alps: -11, next0: 29, next1: 27 },
    Ladder { amps: -2, alps: -11, next0: 28, next1: 30 },
    Ladder { amps: -1, alps: -22, next0: 39, next1: 29 },
    Ladder { amps: -4, alps: -7, next0: 30, next1: 32 },
    Ladder { amps: -6, alps: -5, next0: 33, next1: 31 },
    Ladder { amps: -6, alps: -5, next0: 32, next1: 25 },
    Ladder { amps: -3, alps: -8, next0: 35, next1: 33 },
    Ladder { amps: -2, alps: -12, next0: 36, next1: 38 },
    Ladder { amps: -2, alps: -12, next0: 37, next1: 35 },
    Ladder { amps: -3, alps: -8, next0: 38, next1: 40 },
    Ladder { amps: -6, alps: -5, next0: 41, next1: 48 },
    Ladder { amps: -6, alps: -5, next0: 40, next1: 31 },
    Ladder { amps: -5, alps: -6, next0: 43, next1: 41 },
    Ladder { amps: -1, alps: -24, next0: 94, next1: 42 },
    Ladder { amps: -3, alps: -8, next0: 45, next1: 43 },
    Ladder { amps: -2, alps: -12, next0: 42, next1: 44 },
    Ladder { amps: -2, alps: -12, next0: 47, next1: 45 },
    Ladder { amps: -3, alps: -8, next0: 44, next1: 46 },
    Ladder { amps: -1, alps: -24, next0: 125, next1: 47 },
    Ladder { amps: -5, alps: -6, next0: 46, next1: 48 },
    Ladder { amps: -6, alps: -5, next0: 49, next1: 49 },
    Ladder { amps: -2, alps: -13, next0: 152, next1: 164 },
    Ladder { amps: -4, alps: -7, next0: 51, next1: 49 },
    Ladder { amps: -3, alps: -9, next0: 164, next1: 168 },
    Ladder { amps: -3, alps: -9, next0: 55, next1: 51 },
    Ladder { amps: -4, alps: -7, next0: 168, next1: 170 },
    Ladder { amps: -2, alps: -13, next0: 67, next1: 55 },
    Ladder { amps: -6, alps: -5, next0: 170, next1: 49 },
    Ladder { amps: -6, alps: -5, next0: 51, next1: 170 },
    Ladder { amps: -1, alps: -72, next0: 50, next1: 74 },
    Ladder { amps: -4, alps: -7, next0: 53, next1: 49 },
    Ladder { amps: -1, alps: -61, next0: 50, next1: 74 },
    Ladder { amps: -3, alps: -8, next0: 55, next1: 49 },
    Ladder { amps: -1, alps: -51, next0: 52, next1: 76 },
    Ladder { amps: -3, alps: -9, next0: 57, next1: 51 },
    Ladder { amps: -1, alps: -46, next0: 54, next1: 76 },
    Ladder { amps: -2, alps: -10, next0: 59, next1: 53 },
    Ladder { amps: -1, alps: -43, next0: 56, next1: 78 },
    Ladder { amps: -2, alps: -11, next0: 61, next1: 53 },
    Ladder { amps: -1, alps: -41, next0: 58, next1: 80 },
    Ladder { amps: -2, alps: -12, next0: 63, next1: 55 },
    Ladder { amps: -1, alps: -39, next0: 60, next1: 82 },
    Ladder { amps: -2, alps: -12, next0: 65, next1: 55 },
    Ladder { amps: -1, alps: -37, next0: 62, next1: 84 },
    Ladder { amps: -2, alps: -13, next0: 67, next1: 57 },
    Ladder { amps: -1, alps: -36, next0: 64, next1: 86 },
    Ladder { amps: -1, alps: -14, next0: 69, next1: 59 },
    Ladder { amps: -1, alps: -35, next0: 66, next1: 88 },
    Ladder { amps: -1, alps: -14, next0: 71, next1: 59 },
    Ladder { amps: -1, alps: -34, next0: 68, next1: 90 },
    Ladder { amps: -1, alps: -15, next0: 73, next1: 61 },
    Ladder { amps: -1, alps: -33, next0: 70, next1: 92 },
    Ladder { amps: -1, alps: -15, next0: 75, next1: 61 },
    Ladder { amps: -1, alps: -32, next0: 72, next1: 94 },
    Ladder { amps: -1, alps: -15, next0: 77, next1: 63 },
    Ladder { amps: -1, alps: -31, next0: 74, next1: 96 },
    Ladder { amps: -1, alps: -16, next0: 79, next1: 65 },
    Ladder { amps: -1, alps: -31, next0: 76, next1: 98 },
    Ladder { amps: -1, alps: -16, next0: 81, next1: 67 },
    Ladder { amps: -1, alps: -30, next0: 78, next1: 100 },
    Ladder { amps: -1, alps: -17, next0: 83, next1: 67 },
    Ladder { amps: -1, alps: -29, next0: 80, next1: 102 },
    Ladder { amps: -1, alps: -17, next0: 85, next1: 69 },
    Ladder { amps: -1, alps: -29, next0: 82, next1: 104 },
    Ladder { amps: -1, alps: -18, next0: 87, next1: 71 },
    Ladder { amps: -1, alps: -28, next0: 84, next1: 104 },
    Ladder { amps: -1, alps: -18, next0: 89, next1: 73 },
    Ladder { amps: -1, alps: -28, next0: 86, next1: 108 },
    Ladder { amps: -1, alps: -18, next0: 91, next1: 73 },
    Ladder { amps: -1, alps: -27, next0: 88, next1: 108 },
    Ladder { amps: -1, alps: -19, next0: 93, next1: 75 },
    Ladder { amps: -1, alps: -27, next0: 90, next1: 112 },
    Ladder { amps: -1, alps: -19, next0: 95, next1: 77 },
    Ladder { amps: -1, alps: -26, next0: 92, next1: 112 },
    Ladder { amps: -1, alps: -20, next0: 97, next1: 79 },
    Ladder { amps: -1, alps: -26, next0: 94, next1: 114 },
    Ladder { amps: -1, alps: -20, next0: 99, next1: 81 },
    Ladder { amps: -1, alps: -25, next0: 96, next1: 116 },
    Ladder { amps: -1, alps: -20, next0: 101, next1: 83 },
    Ladder { amps: -1, alps: -25, next0: 98, next1: 118 },
    Ladder { amps: -1, alps: -21, next0: 103, next1: 83 },
    Ladder { amps: -1, alps: -24, next0: 100, next1: 120 },
    Ladder { amps: -1, alps: -21, next0: 105, next1: 85 },
    Ladder { amps: -1, alps: -24, next0: 102, next1: 122 },
    Ladder { amps: -1, alps: -22, next0: 107, next1: 87 },
    Ladder { amps: -1, alps: -23, next0: 104, next1: 124 },
    Ladder { amps: -1, alps: -22, next0: 109, next1: 89 },
    Ladder { amps: -1, alps: -23, next0: 106, next1: 126 },
    Ladder { amps: -1, alps: -22, next0: 111, next1: 91 },
    Ladder { amps: -1, alps: -22, next0: 108, next1: 128 },
    Ladder { amps: -1, alps: -23, next0: 113, next1: 93 },
    Ladder { amps: -1, alps: -22, next0: 110, next1: 130 },
    Ladder { amps: -1, alps: -23, next0: 115, next1: 95 },
    Ladder { amps: -1, alps: -22, next0: 112, next1: 132 },
    Ladder { amps: -1, alps: -24, next0: 117, next1: 97 },
    Ladder { amps: -1, alps: -21, next0: 114, next1: 134 },
    Ladder { amps: -1, alps: -24, next0: 119, next1: 99 },
    Ladder { amps: -1, alps: -21, next0: 116, next1: 136 },
    Ladder { amps: -1, alps: -25, next0: 121, next1: 101 },
    Ladder { amps: -1, alps: -20, next0: 118, next1: 136 },
    Ladder { amps: -1, alps: -25, next0: 123, next1: 103 },
    Ladder { amps: -1, alps: -20, next0: 120, next1: 138 },
    Ladder { amps: -1, alps: -26, next0: 125, next1: 105 },
    Ladder { amps: -1, alps: -20, next0: 122, next1: 140 },
    Ladder { amps: -1, alps: -26, next0: 127, next1: 107 },
    Ladder { amps: -1, alps: -19, next0: 124, next1: 142 },
    Ladder { amps: -1, alps: -27, next0: 129, next1: 107 },
    Ladder { amps: -1, alps: -19, next0: 126, next1: 144 },
    Ladder { amps: -1, alps: -27, next0: 131, next1: 111 },
    Ladder { amps: -1, alps: -18, next0: 128, next1: 146 },
    Ladder { amps: -1, alps: -28, next0: 133, next1: 111 },
    Ladder { amps: -1, alps: -18, next0: 130, next1: 146 },
    Ladder { amps: -1, alps: -28, next0: 135, next1: 115 },
    Ladder { amps: -1, alps: -18, next0: 132, next1: 148 },
    Ladder { amps: -1, alps: -29, next0: 137, next1: 115 },
    Ladder { amps: -1, alps: -17, next0: 134, next1: 150 },
    Ladder { amps: -1, alps: -29, next0: 139, next1: 117 },
    Ladder { amps: -1, alps: -17, next0: 136, next1: 152 },
    Ladder { amps: -1, alps: -30, next0: 141, next1: 119 },
    Ladder { amps: -1, alps: -16, next0: 138, next1: 152 },
    Ladder { amps: -1, alps: -31, next0: 143, next1: 121 },
    Ladder { amps: -1, alps: -16, next0: 140, next1: 154 },
    Ladder { amps: -1, alps: -31, next0: 145, next1: 123 },
    Ladder { amps: -1, alps: -15, next0: 142, next1: 156 },
    Ladder { amps: -1, alps: -32, next0: 147, next1: 125 },
    Ladder { amps: -1, alps: -15, next0: 144, next1: 158 },
    Ladder { amps: -1, alps: -33, next0: 149, next1: 127 },
    Ladder { amps: -1, alps: -15, next0: 146, next1: 158 },
    Ladder { amps: -1, alps: -34, next0: 151, next1: 129 },
    Ladder { amps: -1, alps: -14, next0: 148, next1: 160 },
    Ladder { amps: -1, alps: -35, next0: 153, next1: 131 },
    Ladder { amps: -1, alps: -14, next0: 150, next1: 160 },
    Ladder { amps: -1, alps: -36, next0: 155, next1: 133 },
    Ladder { amps: -2, alps: -13, next0: 152, next1: 162 },
    Ladder { amps: -1, alps: -37, next0: 157, next1: 135 },
    Ladder { amps: -2, alps: -12, next0: 154, next1: 164 },
    Ladder { amps: -1, alps: -39, next0: 159, next1: 137 },
    Ladder { amps: -2, alps: -12, next0: 156, next1: 164 },
    Ladder { amps: -1, alps: -41, next0: 161, next1: 139 },
    Ladder { amps: -2, alps: -11, next0: 158, next1: 166 },
    Ladder { amps: -1, alps: -43, next0: 163, next1: 141 },
    Ladder { amps: -2, alps: -10, next0: 160, next1: 166 },
    Ladder { amps: -1, alps: -46, next0: 165, next1: 143 },
    Ladder { amps: -3, alps: -9, next0: 162, next1: 168 },
    Ladder { amps: -1, alps: -51, next0: 167, next1: 143 },
    Ladder { amps: -3, alps: -8, next0: 164, next1: 170 },
    Ladder { amps: -1, alps: -61, next0: 169, next1: 145 },
    Ladder { amps: -4, alps: -7, next0: 166, next1: 170 },
    Ladder { amps: -1, alps: -72, next0: 169, next1: 145 },
    Ladder { amps: -6, alps: -5, next0: 168, next1: 49 },
    Ladder { amps: 0, alps: -108, next0: 171, next1: 171 },
    Ladder { amps: 0, alps: -108, next0: 172, next1: 172 },
    Ladder { amps: -6, alps: -5, next0: 173, next1: 173 },
];

const ELS_EXP_TAB: [u32; 145] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 4, 4, 5,
    6, 7, 8, 10, 11, 13, 16, 18, 21, 25, 29, 34, 40, 47, 54, 64,
    74, 87, 101, 118, 138, 161, 188, 219, 256, 298, 348, 406, 474, 552, 645, 752,
    877, 1024, 1194, 1393, 1625, 1896, 2211, 2580, 3010, 3511, 4096, 4778, 5573, 6501, 7584, 8847,
    10321, 12040, 14045, 16384, 19112, 22295, 26007, 30339, 35391, 41285, 48160, 56180, 65536, 76288, 89088, 103936,
    121344, 141312, 165120, 192512, 224512, 262144, 305664, 356608, 416000, 485376, 566016, 660480, 770560, 898816, 1048576, 1223168,
    1426688, 1664256, 1941504, 2264832, 2642176, 3082240, 3595520, 4194304, 4892672, 5707520, 6657792, 7766784, 9060096, 10568960, 12328960, 14382080,
    16777216,
];

const ELS_JOTS_PER_BYTE: i32 = 36;
const ELS_MAX: i32 = 1 << 24;

struct ElsDecCtx {
    data: Vec<u8>,
    pos: usize,
    x: u32,
    j: i32,
    t: i32,
    diff: i32,
    err: i32,
}

impl ElsDecCtx {
    fn new(src: &[u8]) -> Self {
        let mut ctx = Self {
            data: src.to_vec(),
            pos: 0,
            x: 0,
            j: ELS_JOTS_PER_BYTE,
            t: ELS_MAX,
            diff: 0,
            err: 0,
        };
        let nbytes;
        if ctx.data.len() >= 3 {
            ctx.x = ((ctx.data[0] as u32) << 16) | ((ctx.data[1] as u32) << 8) | ctx.data[2] as u32;
            nbytes = 3;
        } else if ctx.data.len() == 2 {
            ctx.x = ((ctx.data[0] as u32) << 8) | ctx.data[1] as u32;
            nbytes = 2;
        } else {
            ctx.x = ctx.data.first().copied().unwrap_or(0) as u32;
            nbytes = 1;
        }
        ctx.pos = nbytes.min(ctx.data.len());
        let last = ELS_EXP_TAB[ELS_JOTS_PER_BYTE as usize * 4 - 1] as i32;
        ctx.diff = (ELS_MAX.wrapping_sub(ctx.x as i32)).min(ELS_MAX.wrapping_sub(last));
        ctx
    }

    fn allowable(idx: i32) -> u32 {
        // pAllowable points at els_exp_tab[108]; the C code relies on the
        // surrounding entries staying in bounds for small negative offsets.
        let i = 108 + idx;
        let i = i.clamp(0, ELS_EXP_TAB.len() as i32 - 1) as usize;
        ELS_EXP_TAB[i]
    }

    fn import_byte(&mut self) -> i32 {
        if self.pos >= self.data.len() {
            self.err = AVERROR_EOF;
            return AVERROR_EOF;
        }
        self.x = (self.x << 8) | self.data[self.pos] as u32;
        self.pos += 1;
        self.j += ELS_JOTS_PER_BYTE;
        self.t = self.t.wrapping_shl(8);
        0
    }

    fn decode_bit(&mut self, rung: &mut u8) -> i32 {
        if self.err != 0 {
            return 0;
        }
        let r = (*rung as usize).min(LADDER.len() - 1);
        let lad = LADDER[r];
        let mut z = Self::allowable(self.j + lad.alps as i32);
        self.t = self.t.wrapping_sub(z as i32);
        self.diff = self.diff.wrapping_sub(z as i32);
        if self.diff > 0 {
            return (*rung & 1) as i32;
        }

        let bit;
        if (self.t as u32) > self.x {
            self.j += lad.amps as i32;
            while (self.t as u32) > Self::allowable(self.j) {
                self.j += 1;
                if self.j > 36 {
                    break;
                }
            }
            if self.j <= 0 {
                let ret = self.import_byte();
                if ret < 0 {
                    return ret;
                }
            }
            z = self.t as u32;
            bit = (*rung & 1) as i32;
            *rung = lad.next0;
        } else {
            self.x = self.x.wrapping_sub(self.t as u32);
            self.t = z as i32;

            self.j += lad.alps as i32;
            if self.j <= 0 {
                z = z.wrapping_shl(8);
                let ret = self.import_byte();
                if ret < 0 {
                    return ret;
                }
                if self.j <= 0 {
                    z = z.wrapping_shl(8);
                    let ret = self.import_byte();
                    if ret < 0 {
                        return ret;
                    }
                    while Self::allowable(self.j - 1) >= z {
                        self.j -= 1;
                    }
                }
            }
            bit = 1 - (*rung & 1) as i32;
            *rung = lad.next1;
        }
        self.diff = (z as i32)
            .wrapping_sub(self.x as i32)
            .min((z as i32).wrapping_sub(Self::allowable(self.j - 1) as i32));
        bit
    }
}

#[derive(Clone, Copy, Default)]
struct ElsRungNode {
    rung: u8,
    next_index: u16,
}

struct ElsUnsignedRung {
    prefix_rung: [u8; 11],
    rem_rung_list: Vec<ElsRungNode>,
    avail_index: u16,
}

impl ElsUnsignedRung {
    fn new() -> Self {
        Self { prefix_rung: [0; 11], rem_rung_list: Vec::new(), avail_index: 0 }
    }

    fn decode_unsigned(&mut self, ctx: &mut ElsDecCtx) -> u32 {
        if ctx.err != 0 {
            return 0;
        }
        let mut n = 0usize;
        while n < 11 {
            if ctx.decode_bit(&mut self.prefix_rung[n]) != 0 {
                break;
            }
            n += 1;
        }
        if ctx.err != 0 || n >= 10 {
            ctx.err = AVERROR_INVALIDDATA;
            return 0;
        }
        if n == 0 {
            return 0;
        }
        if self.rem_rung_list.is_empty() {
            self.rem_rung_list = vec![ElsRungNode::default(); 64];
            self.avail_index = 10;
        }
        let mut rung_idx = 0usize;
        let mut r = 0u32;
        let mut bit = 0i32;
        for i in 0..n {
            if i == 0 {
                rung_idx = n;
            } else {
                if self.rem_rung_list[rung_idx].next_index == 0 {
                    if self.rem_rung_list.len() <= self.avail_index as usize + 2 {
                        self.rem_rung_list.resize(self.rem_rung_list.len() + 64, ElsRungNode::default());
                    }
                    self.rem_rung_list[rung_idx].next_index = self.avail_index;
                    self.avail_index += 2;
                }
                rung_idx = self.rem_rung_list[rung_idx].next_index as usize + bit as usize;
            }
            if rung_idx >= self.rem_rung_list.len() {
                ctx.err = AVERROR_INVALIDDATA;
                return 0;
            }
            bit = ctx.decode_bit(&mut self.rem_rung_list[rung_idx].rung);
            if ctx.err != 0 {
                return bit as u32;
            }
            r = (r << 1) + bit as u32;
        }
        (1u32 << n) - 1 + r
    }
}

// -------------------------------------------------------------- simple IDCT

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;

fn idct_row_cond_dc(row: &mut [i16]) {
    // DC-only shortcut: all coefficients except row[0] are zero.
    if row[1..8].iter().all(|&v| v == 0) {
        let temp = (row[0] as i32).wrapping_mul(1 << DC_SHIFT) & 0xffff;
        let temp = temp as u16;
        for v in row.iter_mut() {
            *v = temp as i16;
        }
        return;
    }

    let mut a0 = (W4 as u32).wrapping_mul(row[0] as u32).wrapping_add(1 << (ROW_SHIFT - 1)) as i32;
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 as u32).wrapping_mul(row[2] as u32) as i32);
    a1 = a1.wrapping_add((W6 as u32).wrapping_mul(row[2] as u32) as i32);
    a2 = a2.wrapping_sub((W6 as u32).wrapping_mul(row[2] as u32) as i32);
    a3 = a3.wrapping_sub((W2 as u32).wrapping_mul(row[2] as u32) as i32);

    let mut b0 = W1.wrapping_mul(row[1] as i32);
    b0 = b0.wrapping_add(W3.wrapping_mul(row[3] as i32));
    let mut b1 = W3.wrapping_mul(row[1] as i32);
    b1 = b1.wrapping_sub(W7.wrapping_mul(row[3] as i32));
    let mut b2 = W5.wrapping_mul(row[1] as i32);
    b2 = b2.wrapping_sub(W1.wrapping_mul(row[3] as i32));
    let mut b3 = W7.wrapping_mul(row[1] as i32);
    b3 = b3.wrapping_sub(W5.wrapping_mul(row[3] as i32));

    if row[4..8].iter().any(|&v| v != 0) {
        a0 = a0
            .wrapping_add((W4 as u32).wrapping_mul(row[4] as u32) as i32)
            .wrapping_add((W6 as u32).wrapping_mul(row[6] as u32) as i32);
        a1 = a1
            .wrapping_sub((W4 as u32).wrapping_mul(row[4] as u32) as i32)
            .wrapping_sub((W2 as u32).wrapping_mul(row[6] as u32) as i32);
        a2 = a2
            .wrapping_sub((W4 as u32).wrapping_mul(row[4] as u32) as i32)
            .wrapping_add((W2 as u32).wrapping_mul(row[6] as u32) as i32);
        a3 = a3
            .wrapping_add((W4 as u32).wrapping_mul(row[4] as u32) as i32)
            .wrapping_sub((W6 as u32).wrapping_mul(row[6] as u32) as i32);

        b0 = b0.wrapping_add(W5.wrapping_mul(row[5] as i32));
        b0 = b0.wrapping_add(W7.wrapping_mul(row[7] as i32));
        b1 = b1.wrapping_sub(W1.wrapping_mul(row[5] as i32));
        b1 = b1.wrapping_sub(W5.wrapping_mul(row[7] as i32));
        b2 = b2.wrapping_add(W7.wrapping_mul(row[5] as i32));
        b2 = b2.wrapping_add(W3.wrapping_mul(row[7] as i32));
        b3 = b3.wrapping_add(W3.wrapping_mul(row[5] as i32));
        b3 = b3.wrapping_sub(W1.wrapping_mul(row[7] as i32));
    }

    row[0] = (a0.wrapping_add(b0) >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) >> ROW_SHIFT) as i16;
}

fn idct_sparse_col(block: &mut [i16; 64], col: usize) {
    let c = |k: usize| block[col + 8 * k];
    let mut a0 = (W4 as u32).wrapping_mul(
        (c(0) as i32).wrapping_add((1i32 << (COL_SHIFT - 1)) / W4) as u32,
    ) as i32;
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add((W2 as u32).wrapping_mul(c(2) as u32) as i32);
    a1 = a1.wrapping_add((W6 as u32).wrapping_mul(c(2) as u32) as i32);
    a2 = a2.wrapping_sub((W6 as u32).wrapping_mul(c(2) as u32) as i32);
    a3 = a3.wrapping_sub((W2 as u32).wrapping_mul(c(2) as u32) as i32);

    let mut b0 = W1.wrapping_mul(c(1) as i32);
    let mut b1 = W3.wrapping_mul(c(1) as i32);
    let mut b2 = W5.wrapping_mul(c(1) as i32);
    let mut b3 = W7.wrapping_mul(c(1) as i32);

    b0 = b0.wrapping_add(W3.wrapping_mul(c(3) as i32));
    b1 = b1.wrapping_sub(W7.wrapping_mul(c(3) as i32));
    b2 = b2.wrapping_sub(W1.wrapping_mul(c(3) as i32));
    b3 = b3.wrapping_sub(W5.wrapping_mul(c(3) as i32));

    if c(4) != 0 {
        a0 = a0.wrapping_add((W4 as u32).wrapping_mul(c(4) as u32) as i32);
        a1 = a1.wrapping_sub((W4 as u32).wrapping_mul(c(4) as u32) as i32);
        a2 = a2.wrapping_sub((W4 as u32).wrapping_mul(c(4) as u32) as i32);
        a3 = a3.wrapping_add((W4 as u32).wrapping_mul(c(4) as u32) as i32);
    }
    if c(5) != 0 {
        b0 = b0.wrapping_add(W5.wrapping_mul(c(5) as i32));
        b1 = b1.wrapping_sub(W1.wrapping_mul(c(5) as i32));
        b2 = b2.wrapping_add(W7.wrapping_mul(c(5) as i32));
        b3 = b3.wrapping_add(W3.wrapping_mul(c(5) as i32));
    }
    if c(6) != 0 {
        a0 = a0.wrapping_add((W6 as u32).wrapping_mul(c(6) as u32) as i32);
        a1 = a1.wrapping_sub((W2 as u32).wrapping_mul(c(6) as u32) as i32);
        a2 = a2.wrapping_add((W2 as u32).wrapping_mul(c(6) as u32) as i32);
        a3 = a3.wrapping_sub((W6 as u32).wrapping_mul(c(6) as u32) as i32);
    }
    if c(7) != 0 {
        b0 = b0.wrapping_add(W7.wrapping_mul(c(7) as i32));
        b1 = b1.wrapping_sub(W5.wrapping_mul(c(7) as i32));
        b2 = b2.wrapping_add(W3.wrapping_mul(c(7) as i32));
        b3 = b3.wrapping_sub(W1.wrapping_mul(c(7) as i32));
    }

    block[col] = (a0.wrapping_add(b0) >> COL_SHIFT) as i16;
    block[col + 8] = (a1.wrapping_add(b1) >> COL_SHIFT) as i16;
    block[col + 16] = (a2.wrapping_add(b2) >> COL_SHIFT) as i16;
    block[col + 24] = (a3.wrapping_add(b3) >> COL_SHIFT) as i16;
    block[col + 32] = (a3.wrapping_sub(b3) >> COL_SHIFT) as i16;
    block[col + 40] = (a2.wrapping_sub(b2) >> COL_SHIFT) as i16;
    block[col + 48] = (a1.wrapping_sub(b1) >> COL_SHIFT) as i16;
    block[col + 56] = (a0.wrapping_sub(b0) >> COL_SHIFT) as i16;
}

fn simple_idct(block: &mut [i16; 64]) {
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[i * 8..i * 8 + 8]);
        idct_row_cond_dc(&mut row);
        block[i * 8..i * 8 + 8].copy_from_slice(&row);
    }
    for i in 0..8 {
        idct_sparse_col(block, i);
    }
}

// --------------------------------------------------------------- bit reader

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    size: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, size: data.len() * 8 }
    }

    fn left(&self) -> isize {
        self.size as isize - self.pos as isize
    }

    fn bit(&mut self) -> u32 {
        if self.pos < self.size {
            let b = (self.data[self.pos >> 3] >> (7 - (self.pos & 7))) & 1;
            self.pos += 1;
            b as u32
        } else {
            self.pos = (self.pos + 1).min(self.size + 8);
            0
        }
    }

    fn get_bits(&mut self, n: u32) -> u32 {
        let mut v = 0u32;
        for _ in 0..n.min(32) {
            v = (v << 1) | self.bit();
        }
        v
    }

    fn skip_bits(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.size + 8);
    }
}

fn get_xbits(br: &mut Bits, n: u32) -> i32 {
    if n == 0 {
        return 0;
    }
    let v = br.get_bits(n) as i32;
    if v & (1 << (n - 1)) != 0 {
        v
    } else {
        v - ((1 << n) - 1)
    }
}

#[derive(Clone)]
struct Huff {
    bits: [u8; 17],
    vals: Vec<u8>,
}

fn decode_huff(br: &mut Bits, h: &Huff) -> Result<u8, i32> {
    let mut code: i32 = 0;
    let mut idx: i32 = 0;
    for len in 1..=16 {
        code = (code << 1) | br.bit() as i32;
        let count = h.bits[len] as i32;
        if count > 0 && code - idx < count {
            let mut pos = 0usize;
            for l in 1..len {
                pos += h.bits[l] as usize;
            }
            pos += (code - idx) as usize;
            return h.vals.get(pos).copied().ok_or(AVERROR_INVALIDDATA);
        }
        idx = (idx + count) << 1;
    }
    Err(AVERROR_INVALIDDATA)
}

// ---------------------------------------------------------------- JPEG part

struct JpgContext {
    dc: [Huff; 2],
    ac: [Huff; 2],
    prev_dc: [i32; 3],
    block: [[i16; 64]; 6],
}

impl JpgContext {
    fn new() -> Self {
        let dc_lum = Huff { bits: BITS_DC_LUMINANCE, vals: DC_VAL.to_vec() };
        let dc_chr = Huff { bits: BITS_DC_CHROMINANCE, vals: DC_VAL.to_vec() };
        let ac_lum = Huff { bits: BITS_AC_LUMINANCE, vals: AC_LUM_VAL.to_vec() };
        let ac_chr = Huff { bits: BITS_AC_CHROMINANCE, vals: AC_CHR_VAL.to_vec() };
        Self { dc: [dc_lum, dc_chr], ac: [ac_lum, ac_chr], prev_dc: [0; 3], block: [[0i16; 64]; 6] }
    }

    fn decode_block(&mut self, br: &mut Bits, plane: usize, bi: usize) -> Result<(), i32> {
        if br.left() < 1 {
            return Err(AVERROR_INVALIDDATA);
        }
        let is_chroma = plane != 0;
        let qmat = if is_chroma { &CHROMA_QUANT } else { &LUMA_QUANT };
        let mut block = [0i16; 64];
        let mut dc = decode_huff(br, &self.dc[is_chroma as usize])? as i32;
        if dc != 0 {
            dc = get_xbits(br, dc as u32);
        }
        dc = dc.wrapping_mul(qmat[0] as i32).wrapping_add(self.prev_dc[plane]);
        block[0] = dc as i16;
        self.prev_dc[plane] = dc;

        let mut pos: i32 = 0;
        let mut ac_iters = 0;
        while pos < 63 {
            // The reference loop has no EOB break; cap iterations so a
            // malformed/truncated stream cannot spin forever.
            ac_iters += 1;
            if ac_iters > 256 {
                break;
            }
            let raw = decode_huff(br, &self.ac[is_chroma as usize])? as i32;
            // ff_mjpeg_build_vlc stores AC symbols as val + 16, with EOB
            // mapped to 16 * 256 so that the run check below terminates.
            let val = if raw == 0 { 16 * 256 } else { raw + 16 };
            pos += val >> 4;
            let val = val & 0xF;
            if pos > 63 {
                self.block[bi] = block;
                return if val != 0 { Err(AVERROR_INVALIDDATA) } else { Ok(()) };
            }
            if val != 0 {
                let v = get_xbits(br, val as u32).wrapping_mul(qmat[pos as usize] as i32);
                block[ZIGZAG[pos as usize]] = v as i16;
            }
        }
        self.block[bi] = block;
        Ok(())
    }
}

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

fn yuv2rgb(out: &mut [u8], ridx: usize, y: i32, u: i32, v: i32) {
    out[ridx] = clip_u8(y.wrapping_add((91881i32.wrapping_mul(v).wrapping_add(32768)) >> 16));
    out[1] = clip_u8(y.wrapping_add(
        ((-22554i32).wrapping_mul(u).wrapping_sub(46802i32.wrapping_mul(v)).wrapping_add(32768)) >> 16,
    ));
    out[2 - ridx] = clip_u8(y.wrapping_add((116130i32.wrapping_mul(u).wrapping_add(32768)) >> 16));
}

fn jpg_unescape(src: &[u8]) -> Vec<u8> {
    let mut dst = Vec::with_capacity(src.len());
    let mut i = 0usize;
    while i < src.len() {
        let x = src[i];
        i += 1;
        dst.push(x);
        if x == 0xFF && i < src.len() && src[i] == 0 {
            i += 1;
        }
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn jpg_decode_data(
    jc: &mut JpgContext,
    width: usize,
    height: usize,
    src: &[u8],
    dst: &mut [u8],
    dst_stride: usize,
    mask: Option<&[u8]>,
    mask_stride: usize,
    mut num_mbs: usize,
    swapuv: bool,
) -> Result<(), i32> {
    let unesc = jpg_unescape(src);
    let mut gb = Bits::new(&unesc);

    let width = align_up(width, 16);
    let mb_w = width >> 4;
    let mb_h = (height + 15) >> 4;
    if num_mbs == 0 {
        num_mbs = mb_w * mb_h * 4;
    }
    for p in jc.prev_dc.iter_mut() {
        *p = 1024;
    }
    let ridx = if swapuv { 2 } else { 0 };
    let mut bx = 0usize;
    let mut by = 0usize;
    for _mb_y in 0..mb_h {
        let mask_row = _mb_y * mask_stride * 2;
        for mb_x in 0..mb_w {
            if let Some(m) = mask {
                let i0 = mask_row + mb_x * 2;
                if m.get(i0).copied().unwrap_or(0) == 0
                    && m.get(i0 + 1).copied().unwrap_or(0) == 0
                    && m.get(i0 + mask_stride).copied().unwrap_or(0) == 0
                    && m.get(i0 + 1 + mask_stride).copied().unwrap_or(0) == 0
                {
                    bx += 16;
                    continue;
                }
            }
            for j in 0..2 {
                for i in 0..2 {
                    if let Some(m) = mask {
                        if m.get(mask_row + mb_x * 2 + i + j * mask_stride).copied().unwrap_or(0) == 0 {
                            continue;
                        }
                    }
                    num_mbs = num_mbs.wrapping_sub(1);
                    jc.decode_block(&mut gb, 0, i + j * 2)?;
                    simple_idct(&mut jc.block[i + j * 2]);
                }
            }
            for i in 1..3 {
                jc.decode_block(&mut gb, i, i + 3)?;
                simple_idct(&mut jc.block[i + 3]);
            }

            for j in 0..16usize {
                let row = by + j;
                if row >= height + 16 {
                    continue;
                }
                for i in 0..16usize {
                    let x = bx + i;
                    let lum = &jc.block[(j >> 3) * 2 + (i >> 3)];
                    let yy = lum[(i & 7) + (j & 7) * 8] as i32;
                    let uu = jc.block[4][(i >> 1) + (j >> 1) * 8] as i32 - 128;
                    let vv = jc.block[5][(i >> 1) + (j >> 1) * 8] as i32 - 128;
                    let off = row * dst_stride + x * 3;
                    if off + 3 <= dst.len() {
                        yuv2rgb(&mut dst[off..off + 3], ridx, yy, uu, vv);
                    }
                }
            }
            if num_mbs == 0 {
                return Ok(());
            }
            bx += 16;
        }
        bx = 0;
        by += 16;
    }
    Ok(())
}

// ----------------------------------------------------------------- ePIC part

#[derive(Clone, Copy)]
struct PixListElem {
    pixel: u32,
    rung: u8,
}

struct PixHashElem {
    pix_id: u32,
    list: Vec<PixListElem>,
}

fn djb2_hash(key: u32) -> usize {
    let mut h: u32 = 5381;
    h = (h.wrapping_mul(33)) ^ ((key >> 24) & 0xFF);
    h = (h.wrapping_mul(33)) ^ ((key >> 16) & 0xFF);
    h = (h.wrapping_mul(33)) ^ ((key >> 8) & 0xFF);
    h = (h.wrapping_mul(33)) ^ (key & 0xFF);
    (h as usize) & (EPIC_HASH_SIZE - 1)
}

#[inline]
fn to_signed(val: u32) -> i32 {
    ((val >> 1) as i32) ^ -((val & 1) as i32)
}

#[inline]
fn mid_pred(a: i32, b: i32, c: i32) -> i32 {
    if a > b {
        if b > c {
            b
        } else if a > c {
            c
        } else {
            a
        }
    } else if c > b {
        b
    } else if c > a {
        c
    } else {
        a
    }
}

struct EPicContext {
    els: ElsDecCtx,
    unsigned_rung: ElsUnsignedRung,
    next_run_pos: usize,
    w_flag_rung: u8,
    n_flag_rung: u8,
    w_ctx_rung: [u8; 256],
    n_ctx_rung: [u8; 512],
    nw_pred_rung: [u8; 256],
    ne_pred_rung: [u8; 256],
    prev_row_rung: [u8; 14],
    runlen_zeroes: [u8; 14],
    runlen_one: u8,
    stack_pos: usize,
    stack: [u32; EPIC_PIX_STACK_SIZE],
    hash: Vec<Vec<PixHashElem>>,
}

impl EPicContext {
    fn new(src: &[u8]) -> Self {
        Self {
            els: ElsDecCtx::new(src),
            unsigned_rung: ElsUnsignedRung::new(),
            next_run_pos: 0,
            w_flag_rung: 0,
            n_flag_rung: 0,
            w_ctx_rung: [0; 256],
            n_ctx_rung: [0; 512],
            nw_pred_rung: [0; 256],
            ne_pred_rung: [0; 256],
            prev_row_rung: [0; 14],
            runlen_zeroes: [0; 14],
            runlen_one: 0,
            stack_pos: 0,
            stack: [0; EPIC_PIX_STACK_SIZE],
            hash: (0..EPIC_HASH_SIZE).map(|_| Vec::new()).collect(),
        }
    }

    fn push_stack(&mut self, pix: u32) {
        let idx = self.stack_pos & EPIC_PIX_STACK_MAX;
        self.stack[idx] = pix;
        self.stack_pos = self.stack_pos.wrapping_add(1);
    }

    fn is_pixel_on_stack(&self, pix: u32) -> bool {
        let n = self.stack_pos.min(EPIC_PIX_STACK_SIZE);
        self.stack[..n].contains(&pix)
    }

    fn hash_find(&self, key: u32) -> Option<(usize, usize)> {
        let idx = djb2_hash(key);
        for (i, e) in self.hash[idx].iter().enumerate() {
            if e.pix_id == key {
                return Some((idx, i));
            }
        }
        None
    }

    fn add_pixel_to_cache(&mut self, key: u32, pix: u32) {
        let idx = djb2_hash(key);
        let bucket = &mut self.hash[idx];
        let ei = match bucket.iter().position(|e| e.pix_id == key) {
            Some(i) => i,
            None => {
                bucket.push(PixHashElem { pix_id: key, list: Vec::new() });
                bucket.len() - 1
            }
        };
        bucket[ei].list.insert(0, PixListElem { pixel: pix, rung: 0 });
    }

    fn cache_entries_for_pixel(&self, pix: u32) -> bool {
        match self.hash_find(pix) {
            Some((b, e)) => !self.hash[b][e].list.is_empty(),
            None => false,
        }
    }

    fn decode_from_cache(&mut self, w: u32, p_pix: &mut u32) -> bool {
        let (b, e) = match self.hash_find(w) {
            Some(v) => v,
            None => return false,
        };
        if self.hash[b][e].list.is_empty() {
            return false;
        }
        let mut li = 0usize;
        while li < self.hash[b][e].list.len() {
            let pixel = self.hash[b][e].list[li].pixel;
            if !self.is_pixel_on_stack(pixel) {
                let bit = self.els.decode_bit(&mut self.hash[b][e].list[li].rung);
                if bit != 0 {
                    *p_pix = pixel;
                    if li != 0 {
                        let elem = self.hash[b][e].list.remove(li);
                        self.hash[b][e].list.insert(0, elem);
                    }
                    return true;
                }
                self.push_stack(pixel);
            }
            li += 1;
        }
        false
    }

    fn decode_component_pred(&mut self, n: i32, w: i32, nw: i32) -> i32 {
        let delta = self.unsigned_rung.decode_unsigned(&mut self.els);
        mid_pred(n, n.wrapping_add(w).wrapping_sub(nw), w).wrapping_sub(to_signed(delta))
    }

    fn decode_pixel_pred(&mut self, x: usize, y: usize, curr_row: &[u32], above_row: &[u32]) -> u32 {
        let (r, g, b);
        if x != 0 && y != 0 {
            let w = curr_row[x - 1];
            let n = above_row[x];
            let nw = above_row[x - 1];
            let gn = ((n >> G_SHIFT) & 0xFF) as i32;
            let gw = ((w >> G_SHIFT) & 0xFF) as i32;
            let gnw = ((nw >> G_SHIFT) & 0xFF) as i32;
            let gg = self.decode_component_pred(gn, gw, gnw);
            let rr = gg.wrapping_add(self.decode_component_pred(
                ((n >> R_SHIFT) & 0xFF) as i32 - gn,
                ((w >> R_SHIFT) & 0xFF) as i32 - gw,
                ((nw >> R_SHIFT) & 0xFF) as i32 - gnw,
            ));
            let bb = gg.wrapping_add(self.decode_component_pred(
                ((n >> B_SHIFT) & 0xFF) as i32 - gn,
                ((w >> B_SHIFT) & 0xFF) as i32 - gw,
                ((nw >> B_SHIFT) & 0xFF) as i32 - gnw,
            ));
            r = rr;
            g = gg;
            b = bb;
        } else {
            let pred = if x != 0 { curr_row[x - 1] } else { above_row[x] };
            let delta = self.unsigned_rung.decode_unsigned(&mut self.els);
            r = ((pred >> R_SHIFT) & 0xFF) as i32 - to_signed(delta);
            let delta = self.unsigned_rung.decode_unsigned(&mut self.els);
            g = ((pred >> G_SHIFT) & 0xFF) as i32 - to_signed(delta);
            let delta = self.unsigned_rung.decode_unsigned(&mut self.els);
            b = ((pred >> B_SHIFT) & 0xFF) as i32 - to_signed(delta);
        }
        if r < 0 || g < 0 || b < 0 || r > 255 || g > 255 || b > 255 {
            return 0;
        }
        ((r as u32) << R_SHIFT) | ((g as u32) << G_SHIFT) | (b as u32)
    }

    fn predict_pixel(&mut self, rung: &mut u8, p_pix: &mut u32, pix: u32) -> bool {
        if self.els.decode_bit(rung) == 0 {
            *p_pix = pix;
            return true;
        }
        self.push_stack(pix);
        false
    }

    fn handle_edges(&mut self, x: usize, y: usize, curr_row: &[u32], above_row: &[u32], p_pix: &mut u32) -> bool {
        if x == 0 && y == 0 {
            let r = self.unsigned_rung.decode_unsigned(&mut self.els);
            let g = self.unsigned_rung.decode_unsigned(&mut self.els);
            let b = self.unsigned_rung.decode_unsigned(&mut self.els);
            *p_pix = (r << R_SHIFT) | (g << G_SHIFT) | b;
            return true;
        }
        if x != 0 {
            let pix = curr_row[x - 1];
            let mut rung = self.w_flag_rung;
            if self.predict_pixel(&mut rung, p_pix, pix) {
                self.w_flag_rung = rung;
                return true;
            }
            self.w_flag_rung = rung;
        }
        if y != 0 {
            let pix = above_row.get(x).copied().unwrap_or(0);
            if self.stack_pos == 0 || self.stack[0] != pix {
                let mut rung = self.n_flag_rung;
                if self.predict_pixel(&mut rung, p_pix, pix) {
                    self.n_flag_rung = rung;
                    return true;
                }
                self.n_flag_rung = rung;
            }
        }
        false
    }

    fn decode_run_length(
        &mut self,
        x: usize,
        _y: usize,
        tile_width: usize,
        curr_row: &[u32],
        above_row: &[u32],
        above2_row: &[u32],
        p_pix: &mut u32,
    ) -> Result<(bool, usize), i32> {
        let mut run: usize = 0;
        let mut got_pixel = false;
        let mut old_wwnew = 0usize;

        let mut w = curr_row[x - 1];
        let mut n = above_row[x];
        let mut ww = curr_row[x - 2];
        let mut nw = above_row[x - 1];
        let mut ne = above_row[x + 1];
        let mut nn = above2_row[x];
        let mut nnw = above2_row[x - 1];
        let mut nww = above_row[x - 2];
        let mut nne = above2_row[x + 1];

        let mut wwnew: usize;
        if self.next_run_pos == x {
            wwnew = 1;
        } else {
            let idx = (((ww != w) as usize) << 7)
                | (((nw != w) as usize) << 6)
                | (((n != ne) as usize) << 5)
                | (((nw != n) as usize) << 4)
                | (((nww != nw) as usize) << 3)
                | (((nne != ne) as usize) << 2)
                | (((nn != n) as usize) << 1)
                | ((nnw != nw) as usize);
            let b = self.els.decode_bit(&mut self.w_ctx_rung[idx & 255]);
            if b < 0 {
                return Err(b);
            }
            wwnew = b as usize;
        }

        if wwnew != 0 {
            self.push_stack(w);
        } else {
            *p_pix = w;
            got_pixel = true;
        }

        let mut rl_guard = 0usize;
        loop {
            rl_guard += 1;
            if rl_guard > tile_width + 64 {
                break;
            }
            let mut nwnew: usize = 1;
            if got_pixel {
                nwnew = (*p_pix != n) as usize;
            } else {
                nwnew = if run != 0 { nwnew } else { (nw != w) as usize };
                let key = (((nw != n) as usize) << 2) | (nwnew << 1) | wwnew;
                match key {
                    0 => {}
                    3 | 5 | 6 | 7 => {
                        if !self.is_pixel_on_stack(n) {
                            let idx = (wwnew << 8)
                                | ((if run != 0 { old_wwnew } else { (ww != w) as usize }) << 7)
                                | (nwnew << 6)
                                | (((n != ne) as usize) << 5)
                                | (((nw != n) as usize) << 4)
                                | (((nww != nw) as usize) << 3)
                                | (((nne != ne) as usize) << 2)
                                | (((nn != n) as usize) << 1)
                                | ((nnw != nw) as usize);
                            let b = self.els.decode_bit(&mut self.n_ctx_rung[idx & 511]);
                            if b == 0 {
                                nwnew = 0;
                                *p_pix = n;
                                got_pixel = true;
                            } else {
                                nwnew = 1;
                                old_wwnew = wwnew;
                                if !self.is_pixel_on_stack(n) {
                                    self.push_stack(n);
                                }
                            }
                        } else {
                            nwnew = 1;
                            old_wwnew = wwnew;
                            if !self.is_pixel_on_stack(n) {
                                self.push_stack(n);
                            }
                        }
                    }
                    _ => {
                        nwnew = 1;
                        old_wwnew = wwnew;
                        if !self.is_pixel_on_stack(n) {
                            self.push_stack(n);
                        }
                    }
                }
            }

            run += 1;
            if x + run >= tile_width - 1 {
                break;
            }

            // UPDATE_NEIGHBOURS(x + run)
            let xx = x + run;
            nnw = nn;
            nn = nne;
            nww = nw;
            nw = n;
            n = ne;
            ne = above_row.get(xx + 1).copied().unwrap_or(0);
            nne = above2_row.get(xx + 1).copied().unwrap_or(0);

            if nwnew == 0 && nw == n && n == ne {
                let start_pos = x + run;
                let pix = above_row.get(start_pos + 1).copied().unwrap_or(0);
                let mut pos = start_pos + 2;
                while pos < tile_width {
                    if above_row.get(pos).copied().unwrap_or(0) != pix {
                        break;
                    }
                    pos += 1;
                }
                let inner_run = pos - start_pos - 1;
                let idx = ceil_log2(inner_run);
                let prev_idx = idx.min(self.prev_row_rung.len() - 1);
                if self.els.decode_bit(&mut self.prev_row_rung[prev_idx]) != 0 {
                    run += inner_run;
                } else {
                    let mut flag = false;
                    let mut rle = 0usize;
                    if idx > 0 {
                        for p in (0..idx).rev() {
                            if (1usize << p) + rle < inner_run {
                                let b = if flag {
                                    self.els.decode_bit(&mut self.runlen_one)
                                } else {
                                    self.els.decode_bit(&mut self.runlen_zeroes[p.min(13)])
                                };
                                if b != 0 {
                                    flag = true;
                                    rle |= 1 << p;
                                }
                            }
                        }
                    }
                    run += rle;
                    break;
                }
                if x + run >= tile_width - 1 {
                    break;
                }
                // LOAD_NEIGHBOURS(x + run)
                let xx = x + run;
                w = curr_row[xx - 1];
                n = above_row[xx];
                ww = curr_row[xx - 2];
                nw = above_row[xx - 1];
                ne = above_row[xx + 1];
                nn = above2_row[xx];
                nnw = above2_row[xx - 1];
                nww = above_row[xx - 2];
                nne = above2_row[xx + 1];
                wwnew = 0;
                nwnew = 0;
            }

            let idx = (wwnew << 7)
                | (nwnew << 6)
                | (((n != ne) as usize) << 5)
                | (((nw != n) as usize) << 4)
                | (((nww != nw) as usize) << 3)
                | (((nne != ne) as usize) << 2)
                | (((nn != n) as usize) << 1)
                | ((nnw != nw) as usize);
            let b = self.els.decode_bit(&mut self.w_ctx_rung[idx & 255]);
            if b < 0 {
                break;
            }
            wwnew = b as usize;
            if wwnew != 0 {
                break;
            }
        }

        self.next_run_pos = x + run;
        Ok((got_pixel, run))
    }

    fn predict_pixel2(&mut self, rung: &mut u8, p_pix: &mut u32, pix: u32) -> bool {
        if self.els.decode_bit(rung) != 0 {
            *p_pix = pix;
            return true;
        }
        self.push_stack(pix);
        false
    }

    fn predict_from_nw_ne(
        &mut self,
        x: usize,
        y: usize,
        run: usize,
        tile_width: usize,
        curr_row: &[u32],
        above_row: &[u32],
        p_pix: &mut u32,
    ) -> bool {
        if x != 0 && y != 0 {
            let nw = above_row[x - 1];
            if nw != curr_row[x - 1] && nw != above_row[x] && !self.is_pixel_on_stack(nw) {
                let idx = (nw & 0xFF) as usize;
                let mut rung = self.nw_pred_rung[idx];
                if self.predict_pixel2(&mut rung, p_pix, nw) {
                    self.nw_pred_rung[idx] = rung;
                    return true;
                }
                self.nw_pred_rung[idx] = rung;
            }
        }
        let pos = x + run - 1;
        if pos < tile_width - 1 && y != 0 {
            let ne = above_row.get(pos + 1).copied().unwrap_or(0);
            if ne != above_row.get(pos).copied().unwrap_or(0) && !self.is_pixel_on_stack(ne) {
                let idx = (ne & 0xFF) as usize;
                let mut rung = self.ne_pred_rung[idx];
                if self.predict_pixel2(&mut rung, p_pix, ne) {
                    self.ne_pred_rung[idx] = rung;
                    return true;
                }
                self.ne_pred_rung[idx] = rung;
            }
        }
        false
    }

    fn decode_tile(&mut self, out: &mut [u32], tile_height: usize, tile_width: usize, stride: usize) -> Result<(), i32> {
        for y in 0..tile_height {
            let above_row: Vec<u32> = if y >= 1 {
                out[(y - 1) * stride..(y - 1) * stride + tile_width].to_vec()
            } else {
                Vec::new()
            };
            let above2_row: Vec<u32> = if y >= 2 {
                out[(y - 2) * stride..(y - 2) * stride + tile_width].to_vec()
            } else {
                Vec::new()
            };
            let mut curr_row = vec![0u32; tile_width];
            let mut x = 0usize;
            self.next_run_pos = 0;
            let mut step_guard = 0usize;
            while x < tile_width {
                step_guard += 1;
                if step_guard > 2 * tile_width + 64 {
                    return Err(AVERROR_INVALIDDATA);
                }
                if self.els.err != 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let pix = if x > 0 { curr_row[x - 1] } else { 0 };
                if y >= 1
                    && x >= 2
                    && pix != curr_row[x - 2]
                    && pix != above_row[x - 1]
                    && pix != above_row[x - 2]
                    && pix != above_row[x]
                    && !self.cache_entries_for_pixel(pix)
                {
                    curr_row[x] = self.decode_pixel_pred(x, y, &curr_row, &above_row);
                    x += 1;
                } else {
                    self.stack_pos = 0;
                    let mut pix_val = 0u32;
                    let (got_pixel, run);
                    if y < 2 || x < 2 || x == tile_width - 1 {
                        let g = self.handle_edges(x, y, &curr_row, &above_row, &mut pix_val);
                        got_pixel = g;
                        run = 1;
                    } else {
                        let (g, r) =
                            self.decode_run_length(x, y, tile_width, &curr_row, &above_row, &above2_row, &mut pix_val)?;
                        got_pixel = g;
                        run = r;
                    }

                    if !got_pixel
                        && !self.predict_from_nw_ne(x, y, run, tile_width, &curr_row, &above_row, &mut pix_val)
                    {
                        let ref_pix = if x > 0 { curr_row[x - 1] } else { 0 };
                        if x == 0 || !self.decode_from_cache(ref_pix, &mut pix_val) {
                            pix_val = self.decode_pixel_pred(x, y, &curr_row, &above_row);
                            if self.is_pixel_on_stack(pix_val) {
                                return Err(AVERROR_INVALIDDATA);
                            }
                            if x > 0 {
                                self.add_pixel_to_cache(ref_pix, pix_val);
                            }
                        }
                    }
                    for _ in 0..run {
                        if x < tile_width {
                            curr_row[x] = pix_val;
                        }
                        x += 1;
                    }
                }
            }
            out[y * stride..y * stride + tile_width].copy_from_slice(&curr_row);
        }
        Ok(())
    }
}

fn ceil_log2(x: usize) -> usize {
    if x <= 1 {
        0
    } else {
        (usize::BITS - (x - 1).leading_zeros()) as usize
    }
}

// ----------------------------------------------------------------- G2M state

struct G2mState {
    width: i32,
    height: i32,
    bpp: i32,
    tile_width: i32,
    tile_height: i32,
    tiles_x: i32,
    tiles_y: i32,
    tile_x: i32,
    tile_y: i32,
    got_header: bool,
    swing: i32,
    framebuf: Vec<u8>,
    framebuf_stride: usize,
    tile_stride: usize,
    epic_buf_stride: usize,
    jpeg_tile: Vec<u8>,
    kempf_buf: Vec<u8>,
    kempf_flags: Vec<u8>,
    cursor: Vec<u8>,
    cursor_stride: usize,
    cursor_fmt: i32,
    cursor_w: i32,
    cursor_h: i32,
    cursor_x: i32,
    cursor_y: i32,
    cursor_hot_x: i32,
    cursor_hot_y: i32,
    swapuv: bool,
    jc: JpgContext,
}

impl G2mState {
    fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            bpp: 0,
            tile_width: 0,
            tile_height: 0,
            tiles_x: 0,
            tiles_y: 0,
            tile_x: 0,
            tile_y: 0,
            got_header: false,
            swing: 0,
            framebuf: Vec::new(),
            framebuf_stride: 0,
            tile_stride: 0,
            epic_buf_stride: 0,
            jpeg_tile: Vec::new(),
            kempf_buf: Vec::new(),
            kempf_flags: Vec::new(),
            cursor: Vec::new(),
            cursor_stride: 0,
            cursor_fmt: 0,
            cursor_w: 0,
            cursor_h: 0,
            cursor_x: 0,
            cursor_y: 0,
            cursor_hot_x: 0,
            cursor_hot_y: 0,
            swapuv: false,
            jc: JpgContext::new(),
        }
    }

    fn ensure_zeroed(buf: &mut Vec<u8>, n: usize) {
        if buf.len() < n {
            buf.resize(n, 0);
        }
    }

    fn init_buffers(&mut self) -> Result<(), i32> {
        if self.width <= 0 || self.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.framebuf_stride = align_up(self.width as usize + 15, 16) * 3;
        let aligned_height = self.height as usize + 15;
        Self::ensure_zeroed(&mut self.framebuf, self.framebuf_stride * aligned_height);

        self.tile_stride = align_up(self.tile_width as usize, 16) * 3;
        self.epic_buf_stride = align_up(self.tile_width as usize * 4, 16);
        let aligned_height = align_up(self.tile_height as usize, 16);
        Self::ensure_zeroed(&mut self.jpeg_tile, self.tile_stride * aligned_height);
        Self::ensure_zeroed(
            &mut self.kempf_buf,
            (self.tile_width as usize + 1) * aligned_height + 64,
        );
        Self::ensure_zeroed(&mut self.kempf_flags, self.tile_width as usize * aligned_height);
        Ok(())
    }

    fn load_cursor(&mut self, gb: &mut ByteReader) -> Result<(), i32> {
        let cur_size = gb.get_be32();
        let cursor_w = gb.get_u8();
        let cursor_h = gb.get_u8();
        let cursor_hot_x = gb.get_u8();
        let cursor_hot_y = gb.get_u8();
        let cursor_fmt = gb.get_u8() as i32;

        let cursor_stride = align_up(cursor_w as usize, if cursor_fmt == 1 { 32 } else { 1 }) * 4;

        if cursor_w < 1 || cursor_w > 256 || cursor_h < 1 || cursor_h > 256 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut cursor_hot_x = cursor_hot_x;
        let mut cursor_hot_y = cursor_hot_y;
        if cursor_hot_x > cursor_w || cursor_hot_y > cursor_h {
            cursor_hot_x = cursor_hot_x.min(cursor_w - 1);
            cursor_hot_y = cursor_hot_y.min(cursor_h - 1);
        }
        if cur_size.wrapping_sub(9) > gb.left() as u32
            || (cursor_w * cursor_h / 4) > cur_size
        {
            return Err(AVERROR_INVALIDDATA);
        }
        if cursor_fmt != 1 && cursor_fmt != 32 {
            return Err(AVERROR_PATCHWELCOME);
        }

        self.cursor = vec![0u8; cursor_stride * cursor_h as usize];
        self.cursor_w = cursor_w as i32;
        self.cursor_h = cursor_h as i32;
        self.cursor_hot_x = cursor_hot_x as i32;
        self.cursor_hot_y = cursor_hot_y as i32;
        self.cursor_fmt = cursor_fmt;
        self.cursor_stride = cursor_stride;

        match cursor_fmt {
            1 => {
                let mut dst_off = 0usize;
                for _j in 0..cursor_h {
                    for _i in (0..cursor_w).step_by(32) {
                        let mut bits = gb.get_be32();
                        for _k in 0..32 {
                            if dst_off < self.cursor.len() {
                                self.cursor[dst_off] = (bits >> 31) as u8;
                            }
                            dst_off += 4;
                            bits <<= 1;
                        }
                    }
                }
                let mut dst_off = 0usize;
                for _j in 0..cursor_h {
                    for _i in (0..cursor_w).step_by(32) {
                        let mut bits = gb.get_be32();
                        for _k in 0..32 {
                            let mask_bit = (bits >> 31) as u8;
                            let p = dst_off;
                            dst_off += 4;
                            if p + 4 <= self.cursor.len() {
                                let v0 = self.cursor[p];
                                match v0.wrapping_mul(2).wrapping_add(mask_bit) {
                                    0 => {
                                        self.cursor[p] = 0xFF;
                                        self.cursor[p + 1] = 0;
                                        self.cursor[p + 2] = 0;
                                        self.cursor[p + 3] = 0;
                                    }
                                    1 => {
                                        self.cursor[p] = 0xFF;
                                        self.cursor[p + 1] = 0xFF;
                                        self.cursor[p + 2] = 0xFF;
                                        self.cursor[p + 3] = 0xFF;
                                    }
                                    _ => {
                                        self.cursor[p] = 0;
                                        self.cursor[p + 1] = 0;
                                        self.cursor[p + 2] = 0;
                                        self.cursor[p + 3] = 0;
                                    }
                                }
                            }
                            bits <<= 1;
                        }
                    }
                }
            }
            32 => {
                gb.skip((self.cursor_h as usize) * (align_up(self.cursor_w as usize, 32) >> 3));
                for _j in 0..self.cursor_h {
                    for _i in 0..self.cursor_w {
                        let val = gb.get_be32();
                        let p = ((_j as usize) * self.cursor_stride) + (_i as usize) * 4;
                        if p + 4 <= self.cursor.len() {
                            self.cursor[p] = (val & 0xFF) as u8;
                            self.cursor[p + 1] = ((val >> 8) & 0xFF) as u8;
                            self.cursor[p + 2] = ((val >> 16) & 0xFF) as u8;
                            self.cursor[p + 3] = ((val >> 24) & 0xFF) as u8;
                        }
                    }
                }
            }
            _ => return Err(AVERROR_PATCHWELCOME),
        }
        Ok(())
    }

    fn paint_cursor(&self, dst: &mut [u8], stride: usize) {
        if self.cursor.is_empty() {
            return;
        }
        let mut x = self.cursor_x - self.cursor_hot_x;
        let mut y = self.cursor_y - self.cursor_hot_y;
        let mut w = self.cursor_w;
        let mut h = self.cursor_h;
        let mut cursor_off = 0usize;

        if x + w > self.width {
            w = self.width - x;
        }
        if y + h > self.height {
            h = self.height - y;
        }
        if x < 0 {
            w += x;
            cursor_off += (-x * 4) as usize;
            x = 0;
        }
        if y < 0 {
            h += y;
            cursor_off += ((-y) as usize) * self.cursor_stride;
            y = 0;
        }
        if w < 0 || h < 0 {
            return;
        }
        for j in 0..h.max(0) as usize {
            for i in 0..w.max(0) as usize {
                let cp = cursor_off + j * self.cursor_stride + i * 4;
                if cp + 4 > self.cursor.len() {
                    continue;
                }
                let dp = (y as usize + j) * stride + (x as usize + i) * 3;
                if dp + 3 > dst.len() {
                    continue;
                }
                let alpha = self.cursor[cp] as i32;
                for k in 0..3 {
                    let src = dst[dp + k] as i32;
                    let new = self.cursor[cp + 1 + k] as i32;
                    dst[dp + k] = ((src * (256 - alpha) + new * alpha) >> 8) as u8;
                }
            }
        }
    }
}

// ------------------------------------------------------------ byte reader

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
    fn tell(&self) -> usize {
        self.pos
    }
    fn get_u8(&mut self) -> u32 {
        if self.pos < self.data.len() {
            let v = self.data[self.pos] as u32;
            self.pos += 1;
            v
        } else {
            0
        }
    }
    fn get_be16(&mut self) -> u32 {
        (self.get_u8() << 8) | self.get_u8()
    }
    fn get_be32(&mut self) -> u32 {
        (self.get_be16() << 16) | self.get_be16()
    }
    fn get_le32(&mut self) -> u32 {
        let a = self.get_u8();
        let b = self.get_u8();
        let c = self.get_u8();
        let d = self.get_u8();
        a | (b << 8) | (c << 16) | (d << 24)
    }
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.data.len());
    }
}

// --------------------------------------------------------------- tile paths

fn epic_jb_decode_tile(st: &mut G2mState, tile_x: i32, tile_y: i32, src: &[u8]) -> Result<(), i32> {
    if src.is_empty() {
        return Ok(());
    }
    let mut pos = 0usize;
    let prefix = src[pos];
    pos += 1;
    let mut extrabytes = 0usize;
    let mut mask = 0x80u8;
    while (prefix & mask) != 0 && extrabytes < 7 {
        mask >>= 1;
        extrabytes += 1;
    }
    if extrabytes > 3 || src.len() - pos < extrabytes {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut els_dsize: u64 = (prefix & ((0x80u8 >> extrabytes).wrapping_sub(1))) as u64;
    for _ in 0..extrabytes {
        els_dsize = (els_dsize << 8) | src[pos] as u64;
        pos += 1;
    }
    if ((src.len() - pos) as u64) < els_dsize {
        return Err(AVERROR_INVALIDDATA);
    }
    let els_dsize = els_dsize as usize;

    let tile_width = ((st.width - tile_x * st.tile_width) as usize).min(st.tile_width as usize);
    let tile_height = ((st.height - tile_y * st.tile_height) as usize).min(st.tile_height as usize);
    let awidth = align_up(tile_width, 16);
    let aheight = align_up(tile_height, 16);

    if tile_width > (1usize << 14) {
        return Err(AVERROR_INVALIDDATA);
    }

    let mut epic_buf = vec![0u32; (st.epic_buf_stride / 4) * aheight];
    if els_dsize != 0 {
        let mut ec = EPicContext::new(&src[pos..pos + els_dsize]);
        let tr_r = ec.unsigned_rung.decode_unsigned(&mut ec.els) as u32;
        let tr_g = ec.unsigned_rung.decode_unsigned(&mut ec.els) as u32;
        let tr_b = ec.unsigned_rung.decode_unsigned(&mut ec.els) as u32;
        if ec.els.err != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        ec.decode_tile(&mut epic_buf, tile_height, tile_width, st.epic_buf_stride / 4)?;

        let dst_base_x = tile_x as usize * st.tile_width as usize * 3;
        let dst_base_y = tile_y as usize * st.tile_height as usize;
        for j in 0..tile_height {
            for i in 0..tile_width {
                let p = epic_buf[j * (st.epic_buf_stride / 4) + i];
                let off = (dst_base_y + j) * st.framebuf_stride + dst_base_x + i * 3;
                if off + 3 <= st.framebuf.len() {
                    st.framebuf[off] = ((p >> R_SHIFT) & 0xFF) as u8;
                    st.framebuf[off + 1] = ((p >> G_SHIFT) & 0xFF) as u8;
                    st.framebuf[off + 2] = (p & 0xFF) as u8;
                }
            }
        }

        if src.len() - pos > els_dsize {
            pos += els_dsize;
            let bstride = align_up(tile_width, 16) >> 3;
            let mut nblocks = 0usize;
            let estride = st.epic_buf_stride / 4;
            let tr = (tr_r << R_SHIFT) | (tr_g << G_SHIFT) | tr_b;

            let flags_len = (aheight >> 3) * bstride;
            for v in st.kempf_flags.iter_mut().take(flags_len) {
                *v = 0;
            }
            for j in (0..tile_height).step_by(8) {
                for i in (0..tile_width).step_by(8) {
                    let fi = (i >> 3) + (j >> 3) * bstride;
                    if fi < st.kempf_flags.len() {
                        st.kempf_flags[fi] = 0;
                    }
                    for k in 0..64 {
                        let ii = i + (k & 7);
                        let jj = j + (k >> 3);
                        let idx = jj * estride + ii;
                        if idx < epic_buf.len() && epic_buf[idx] == tr {
                            if fi < st.kempf_flags.len() {
                                st.kempf_flags[fi] = 1;
                            }
                            nblocks += 1;
                            break;
                        }
                    }
                }
            }

            for v in st.jpeg_tile.iter_mut().take(st.tile_stride * aheight) {
                *v = 0;
            }
            jpg_decode_data(
                &mut st.jc,
                awidth,
                aheight,
                &src[pos..],
                &mut st.jpeg_tile,
                st.tile_stride,
                Some(&st.kempf_flags),
                bstride,
                nblocks,
                st.swapuv,
            )?;

            let dst_base_x = tile_x as usize * st.tile_width as usize * 3;
            let dst_base_y = tile_y as usize * st.tile_height as usize;
            for j in 0..tile_height {
                for i in 0..tile_width {
                    let idx = j * estride + i;
                    if idx < epic_buf.len() && epic_buf[idx] == tr {
                        let d = (dst_base_y + j) * st.framebuf_stride + dst_base_x + i * 3;
                        let s = j * st.tile_stride + i * 3;
                        if d + 3 <= st.framebuf.len() && s + 3 <= st.jpeg_tile.len() {
                            st.framebuf[d..d + 3].copy_from_slice(&st.jpeg_tile[s..s + 3]);
                        }
                    }
                }
            }
        }
    } else {
        let dst_base_x = tile_x as usize * st.tile_width as usize * 3;
        let dst_base_y = tile_y as usize * st.tile_height as usize;
        let mut dst = st.framebuf.clone();
        let dst_slice = &mut dst[dst_base_y * st.framebuf_stride + dst_base_x..];
        jpg_decode_data(
            &mut st.jc,
            tile_width,
            tile_height,
            &src[pos..],
            dst_slice,
            st.framebuf_stride,
            None,
            0,
            0,
            st.swapuv,
        )?;
        st.framebuf = dst;
    }
    Ok(())
}

fn kempf_restore_buf(
    src: &[u8],
    dst: &mut [u8],
    stride: usize,
    jpeg_tile: &[u8],
    tile_stride: usize,
    width: usize,
    height: usize,
    pal: &[u8],
    npal: usize,
    tidx: Option<usize>,
) -> Result<(), i32> {
    let mut gb = Bits::new(src);
    let nb = if npal <= 2 {
        1
    } else if npal <= 4 {
        2
    } else if npal <= 16 {
        4
    } else {
        8
    };
    let align_width = align_up(width, 16);
    for j in 0..height {
        let row_off = j * stride;
        if row_off >= dst.len() {
            break;
        }
        if gb.get_bits(8) != 0 {
            continue;
        }
        for i in 0..width {
            let col = gb.get_bits(nb as u32) as usize;
            if col >= npal {
                return Err(AVERROR_INVALIDDATA);
            }
            let d = row_off + i * 3;
            if d + 3 > dst.len() {
                continue;
            }
            if Some(col) != tidx {
                let s = col * 3;
                if s + 3 <= pal.len() {
                    dst[d..d + 3].copy_from_slice(&pal[s..s + 3]);
                }
            } else {
                let s = j * tile_stride + i * 3;
                if s + 3 <= jpeg_tile.len() {
                    dst[d..d + 3].copy_from_slice(&jpeg_tile[s..s + 3]);
                }
            }
        }
        gb.skip_bits(nb * (align_width - width));
    }
    Ok(())
}

fn kempf_decode_tile(st: &mut G2mState, tile_x: i32, tile_y: i32, src: &[u8]) -> Result<(), i32> {
    if src.len() < 2 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pos = 0usize;
    let width = ((st.width - tile_x * st.tile_width) as usize).min(st.tile_width as usize);
    let height = ((st.height - tile_y * st.tile_height) as usize).min(st.tile_height as usize);
    let dst_base_x = tile_x as usize * st.tile_width as usize * 3;
    let dst_base_y = tile_y as usize * st.tile_height as usize;

    let hdr = src[pos];
    pos += 1;
    let sub_type = hdr >> 5;
    let mut transp = [0u8; 3];

    if sub_type == 0 {
        if pos + 3 > src.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        transp.copy_from_slice(&src[pos..pos + 3]);
        for j in 0..height {
            for i in 0..width {
                let d = (dst_base_y + j) * st.framebuf_stride + dst_base_x + i * 3;
                if d + 3 <= st.framebuf.len() {
                    st.framebuf[d..d + 3].copy_from_slice(&transp);
                }
            }
        }
        return Ok(());
    } else if sub_type == 1 {
        let mut dst = st.framebuf.clone();
        let off = dst_base_y * st.framebuf_stride + dst_base_x;
        jpg_decode_data(
            &mut st.jc,
            width,
            height,
            &src[pos..],
            &mut dst[off..],
            st.framebuf_stride,
            None,
            0,
            0,
            false,
        )?;
        st.framebuf = dst;
        return Ok(());
    }

    if sub_type != 2 {
        if pos + 3 > src.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        transp.copy_from_slice(&src[pos..pos + 3]);
        pos += 3;
    }
    if pos >= src.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let npal = src[pos] as usize + 1;
    pos += 1;
    if src.len() - pos < npal * 3 {
        return Err(AVERROR_INVALIDDATA);
    }
    let mut pal = vec![0u8; 768];
    pal[..npal * 3].copy_from_slice(&src[pos..pos + npal * 3]);
    pos += npal * 3;
    let mut tidx = None;
    if sub_type != 2 {
        for i in 0..npal {
            if pal[i * 3..i * 3 + 3] == transp {
                tidx = Some(i);
                break;
            }
        }
    }

    if src.len() - pos < 2 {
        return Ok(());
    }
    let zsize = ((src[pos] as usize) << 8) | src[pos + 1] as usize;
    pos += 2;
    if src.len() - pos < zsize + usize::from(sub_type != 2) {
        return Err(AVERROR_INVALIDDATA);
    }
    let dlen_max = (st.tile_width as usize + 1) * align_up(st.tile_height as usize, 16);
    let inflated = inflate_zlib(&src[pos..pos + zsize]).map_err(|_| AVERROR_INVALIDDATA)?;
    if inflated.len() > dlen_max {
        return Err(AVERROR_INVALIDDATA);
    }
    pos += zsize;

    let mut dst = st.framebuf.clone();
    let off = dst_base_y * st.framebuf_stride + dst_base_x;
    if sub_type == 2 {
        kempf_restore_buf(
            &inflated,
            &mut dst[off..],
            st.framebuf_stride,
            &[],
            0,
            width,
            height,
            &pal,
            npal,
            tidx,
        )?;
        st.framebuf = dst;
        return Ok(());
    }

    if pos >= src.len() {
        return Err(AVERROR_INVALIDDATA);
    }
    let nblocks = src[pos] as usize + 1;
    pos += 1;
    let mut cblocks = 0usize;
    let bstride = align_up(width, 16) >> 3;
    let mut bits = 0i32;
    let mut bitbuf = 0u8;
    let bh = align_up(height, 16) >> 4;
    let bw = align_up(width, 16) >> 4;
    for i in 0..bh {
        for j in 0..bw {
            if bits == 0 {
                if pos >= src.len() {
                    return Err(AVERROR_INVALIDDATA);
                }
                bitbuf = src[pos];
                pos += 1;
                bits = 8;
            }
            let coded = (bitbuf & 1) as usize;
            bits -= 1;
            bitbuf >>= 1;
            cblocks += coded;
            if cblocks > nblocks {
                return Err(AVERROR_INVALIDDATA);
            }
            let idx0 = j * 2 + i * 2 * bstride;
            let idx1 = j * 2 + 1 + i * 2 * bstride;
            let idx2 = j * 2 + (i * 2 + 1) * bstride;
            let idx3 = j * 2 + 1 + (i * 2 + 1) * bstride;
            for idx in [idx0, idx1, idx2, idx3] {
                if idx < st.kempf_flags.len() {
                    st.kempf_flags[idx] = coded as u8;
                }
            }
        }
    }

    for v in st.jpeg_tile.iter_mut().take(st.tile_stride * height) {
        *v = 0;
    }
    jpg_decode_data(
        &mut st.jc,
        width,
        height,
        &src[pos..],
        &mut st.jpeg_tile,
        st.tile_stride,
        Some(&st.kempf_flags),
        bstride,
        nblocks * 4,
        false,
    )?;

    kempf_restore_buf(
        &inflated,
        &mut dst[off..],
        st.framebuf_stride,
        &st.jpeg_tile,
        st.tile_stride,
        width,
        height,
        &pal,
        npal,
        tidx,
    )?;
    st.framebuf = dst;
    Ok(())
}

// ---------------------------------------------------------------- decoder

/// Go2Meeting decoder.
#[derive(Debug)]
pub struct G2mDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    st: G2mState,
}

impl std::fmt::Debug for G2mState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2mState")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("tile", &(self.tile_width, self.tile_height))
            .finish()
    }
}

impl std::fmt::Debug for JpgContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JpgContext").finish()
    }
}

impl Default for G2mDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            st: G2mState::new(),
        }
    }
}

impl G2mDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let st = &mut self.st;
        let mut bc = ByteReader::new(data);
        let magic = bc.get_be32();
        if (magic & !0xF) != u32::from_be_bytes(*b"G2M0") || (magic & 0xF) < 2 || (magic & 0xF) > 5 {
            return Err(AVERROR_INVALIDDATA);
        }
        st.swapuv = magic == u32::from_be_bytes(*b"G2M2");

        let mut got_header = false;
        while bc.left() > 5 {
            let chunk_size = bc.get_le32().wrapping_sub(1);
            let chunk_type = bc.get_u8();
            let chunk_start = bc.tell();
            if chunk_size as usize > bc.left() {
                break;
            }
            match chunk_type {
                DISPLAY_INFO => {
                    got_header = false;
                    st.got_header = false;
                    if chunk_size < 21 {
                        // fall through to the chunk skip
                    } else {
                        st.width = bc.get_be32() as i32;
                        st.height = bc.get_be32() as i32;
                        let mut fail = false;
                        if st.width < 16 || st.height < 16 {
                            fail = true;
                        }
                        if !fail {
                            let compression = bc.get_be32() as i32;
                            if compression != 2 && compression != 3 {
                                self.st.width = 0;
                                self.st.height = 0;
                                self.st.tiles_x = 0;
                                self.st.tiles_y = 0;
                                self.st.tile_width = 0;
                                self.st.tile_height = 0;
                                return Err(AVERROR_PATCHWELCOME);
                            }
                            st.swing = compression;
                            let tw = bc.get_be32() as i32;
                            let th = bc.get_be32() as i32;
                            if tw <= 0
                                || th <= 0
                                || ((tw | th) & 0xF) != 0
                                || (tw as i64) * (th as i64) >= i32::MAX as i64 / 4
                            {
                                fail = true;
                            } else {
                                st.tile_width = tw;
                                st.tile_height = th;
                                st.tiles_x = (st.width + tw - 1) / tw;
                                st.tiles_y = (st.height + th - 1) / th;
                                let bpp = bc.get_u8() as i32;
                                st.bpp = bpp;
                                if bpp == 32 {
                                    if bc.left() < 16 || (chunk_size - 21) < 16 {
                                        fail = true;
                                    } else {
                                        let r = bc.get_be32();
                                        let g = bc.get_be32();
                                        let b = bc.get_be32();
                                        if r != 0xFF0000 || g != 0xFF00 || b != 0xFF {
                                            st.width = 0;
                                            st.height = 0;
                                            st.tiles_x = 0;
                                            st.tiles_y = 0;
                                            st.tile_width = 0;
                                            st.tile_height = 0;
                                            return Err(AVERROR_PATCHWELCOME);
                                        }
                                    }
                                } else {
                                    st.width = 0;
                                    st.height = 0;
                                    st.tiles_x = 0;
                                    st.tiles_y = 0;
                                    st.tile_width = 0;
                                    st.tile_height = 0;
                                    return Err(AVERROR_PATCHWELCOME);
                                }
                            }
                            if !fail {
                                if st.init_buffers().is_err() {
                                    fail = true;
                                } else {
                                    got_header = true;
                                }
                            }
                        }
                        if fail {
                            st.width = 0;
                            st.height = 0;
                            st.tiles_x = 0;
                            st.tiles_y = 0;
                            st.tile_width = 0;
                            st.tile_height = 0;
                            return Err(AVERROR_INVALIDDATA);
                        }
                    }
                }
                TILE_DATA => {
                    if st.tiles_x == 0 || st.tiles_y == 0 {
                        // no display info
                    } else if chunk_size < 2 {
                        // invalid tile data size
                    } else {
                        st.tile_x = bc.get_u8() as i32;
                        st.tile_y = bc.get_u8() as i32;
                        if st.tile_x >= st.tiles_x || st.tile_y >= st.tiles_y {
                            // invalid tile position
                        } else {
                            let payload_start = bc.tell();
                            let payload_len = (chunk_size - 2) as usize;
                            let payload = data
                                .get(payload_start..payload_start.saturating_add(payload_len))
                                .unwrap_or(&[]);
                            match st.swing {
                                COMPR_EPIC_J_B => {
                                    let _ = epic_jb_decode_tile(st, st.tile_x, st.tile_y, payload);
                                }
                                COMPR_KEMPF_J_B => {
                                    let _ = kempf_decode_tile(st, st.tile_x, st.tile_y, payload);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                CURSOR_POS => {
                    if chunk_size >= 5 {
                        st.cursor_x = bc.get_be16() as i32;
                        st.cursor_y = bc.get_be16() as i32;
                    }
                }
                CURSOR_SHAPE => {
                    if chunk_size >= 8 {
                        let mut tbc = ByteReader::new(
                            data.get(bc.tell()..)
                                .unwrap_or(&[])
                                .get(..(chunk_size as usize - 4))
                                .unwrap_or(&[]),
                        );
                        let _ = st.load_cursor(&mut tbc);
                    }
                }
                CHUNK_CC | CHUNK_CD => {}
                _ => {}
            }
            let target = chunk_start.wrapping_add(chunk_size as usize);
            let tell = bc.tell();
            if target > tell {
                bc.skip(target - tell);
            }
        }
        if got_header {
            st.got_header = true;
        }

        if st.width > 0 && st.height > 0 && !st.framebuf.is_empty() {
            let w = st.width as usize;
            let h = st.height as usize;
            let stride = st.framebuf_stride;
            let mut out = vec![0u8; w * h * 3];
            for row in 0..h {
                let s = row * stride;
                let d = row * w * 3;
                let n = (w * 3).min(st.framebuf.len().saturating_sub(s));
                if n > 0 && d + n <= out.len() {
                    out[d..d + n].copy_from_slice(&st.framebuf[s..s + n]);
                }
            }
            st.paint_cursor(&mut out, w * 3);

            let mut frame = AVFrame::new();
            frame.format = AV_PIX_FMT_RGB24;
            frame.width = st.width;
            frame.height = st.height;
            frame.linesize[0] = (w * 3) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&out));
            return Ok(Some(frame));
        }
        Ok(None)
    }
}

impl Decoder for G2mDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.st.width = par.width;
        self.st.height = par.height;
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
                let frame = self.decode_frame(pkt.data())?;
                if let Some(f) = frame {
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
        AV_CODEC_ID_G2M
    }

    fn name(&self) -> &'static str {
        "g2m"
    }
}
