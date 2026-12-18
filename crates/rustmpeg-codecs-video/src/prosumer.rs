//! Brooktree ProSumer video decoder - literal port of
//! `libavcodec/prosumer.c`.
//!
//! The bitstream is a LUT-driven token stream that expands into a
//! vertically-predicted YUV 4:1:1 raster, then gets shuffled into
//! `AV_PIX_FMT_YUV411P` planes.
//!
//! # Documented limits
//! * `discard_damaged_percentage` mirrors the upstream `AVCodecContext`
//!   AVOption (default 95) through [`ProsumerDecoder::set_discard_damaged_percentage`].
//! * Widths that are not a multiple of 8 (or non-positive geometry) are
//!   rejected with `AVERROR_INVALIDDATA`; upstream writes past the chroma
//!   planes in that case (undefined behavior), which a safe port cannot do.

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PROSUMER;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV411P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

const LUT_SIZE: usize = 0x2000;
const DEFAULT_DISCARD_DAMAGED_PERCENTAGE: i32 = 95;

#[inline]
fn tb(i: usize) -> u32 {
    1 + u32::from(i > 10) + u32::from(i > 49)
}

/// `table[]` from prosumer.c (literal).
const TABLE: [u16; 730] = [
    0x0000, 0x100, 0x0101, 0x200, 0x0202, 0x300, 0xFFFF, 0x400, 0xFEFE, 0x500, 0x0001, 0x700,
    0x0100, 0x800, 0x00FF, 0x900, 0xFF00, 0xA00, 0x8001, 0x600, 0x8002, 0xB00, 0xFCFC, 0x010,
    0x0404, 0x030, 0x0002, 0xD30, 0xFEFC, 0x020, 0xFCFE, 0x040, 0xFEFF, 0xD20, 0x0808, 0x060,
    0xFFFE, 0x050, 0x0402, 0xC00, 0x0204, 0xC10, 0xF8F8, 0xC30, 0x0201, 0xC40, 0x0102, 0xC60,
    0x0804, 0xF30, 0x0408, 0xE00, 0xF8FC, 0xE10, 0xFCF8, 0xC70, 0x00FE, 0xD00, 0xFE00, 0xD40,
    0xFF01, 0xD50, 0x01FF, 0xD60, 0x0200, 0xD70, 0xFCFF, 0xE20, 0x0104, 0xE30, 0xF0F0, 0xE50,
    0x0401, 0xE70, 0x02FE, 0xF00, 0xFE02, 0xF10, 0xFE01, 0xF20, 0x01FE, 0xF40, 0xFF02, 0xF50,
    0x02FF, 0xF60, 0x8003, 0xC20, 0x8004, 0x070, 0x8005, 0xD10, 0x8006, 0xC50, 0x8007, 0xE60,
    0x8008, 0xE40, 0x8009, 0xF70, 0xFC02, 0x080, 0xFE04, 0x081, 0xFC00, 0x082, 0x02FC, 0x083,
    0x1010, 0x084, 0x00FC, 0x085, 0x0004, 0x086, 0x0400, 0x087, 0xFFFC, 0x088, 0x1008, 0x089,
    0x0810, 0x08A, 0x0802, 0x08B, 0x0208, 0x08C, 0xFEF8, 0x08D, 0xFC01, 0x08E, 0x04FF, 0x08F,
    0xF8FE, 0x090, 0xFC04, 0x091, 0x04FC, 0x092, 0xFF04, 0x093, 0x01FC, 0x094, 0xF0F8, 0x095,
    0xF8F0, 0x096, 0x04FE, 0x097, 0xF0FC, 0x098, 0x0008, 0x099, 0x08FE, 0x09A, 0x01F8, 0x09B,
    0x0800, 0x09C, 0x08FC, 0x09D, 0xFE08, 0x09E, 0xFC08, 0x09F, 0xF800, 0x0A0, 0x0108, 0x0A1,
    0xF802, 0x0A2, 0x0801, 0x0A3, 0x00F8, 0x0A4, 0xF804, 0x0A5, 0xF8FF, 0x0A6, 0xFFF8, 0x0A7,
    0x04F8, 0x0A8, 0x02F8, 0x0A9, 0x1004, 0x0AA, 0x08F8, 0x0AB, 0xF808, 0x0AC, 0x0410, 0x0AD,
    0xFF08, 0x0AE, 0x08FF, 0x0AF, 0xFCF0, 0x0B0, 0xF801, 0x0B1, 0xE0F0, 0x0B2, 0xF3F3, 0x0B3,
    0xF0E0, 0x0B4, 0xFAFA, 0x0B5, 0xF7F7, 0x0B6, 0xFEF0, 0x0B7, 0xF0FE, 0x0B8, 0xE9E9, 0x0B9,
    0xF9F9, 0x0BA, 0x2020, 0x0BB, 0xE0E0, 0x0BC, 0x02F0, 0x0BD, 0x04F0, 0x0BE, 0x2010, 0x0BF,
    0xECEC, 0x0C0, 0xEFEF, 0x0C1, 0x1020, 0x0C2, 0xF5F5, 0x0C3, 0xF4F4, 0x0C4, 0xEDED, 0x0C5,
    0xEAEA, 0x0C6, 0xFBFB, 0x0C7, 0x1002, 0x0C8, 0xF2F2, 0x0C9, 0xF6F6, 0x0CA, 0xF1F1, 0x0CB,
    0xFDFD, 0x0CC, 0x0210, 0x0CD, 0x10FF, 0x0CE, 0xFDFE, 0x0CF, 0x10F8, 0x0D0, 0x1000, 0x0D1,
    0xF001, 0x0D2, 0x1001, 0x0D3, 0x0010, 0x0D4, 0x10FE, 0x0D5, 0xEBEB, 0x0D6, 0xFE10, 0x0D7,
    0x0110, 0x0D8, 0xF000, 0x0D9, 0x08F0, 0x0DA, 0x01F0, 0x0DB, 0x0303, 0x0DC, 0x00F0, 0x0DD,
    0xF002, 0x0DE, 0x10FC, 0x0DF, 0xFC10, 0x0E0, 0xF0FF, 0x0E1, 0xEEEE, 0x0E2, 0xF004, 0x0E3,
    0xFFF0, 0x0E4, 0xF7F8, 0x0E5, 0xF3F2, 0x0E6, 0xF9FA, 0x0E7, 0x0820, 0x0E8, 0x0302, 0x0E9,
    0xE0F8, 0x0EA, 0x0505, 0x0EB, 0x2008, 0x0EC, 0xE8E8, 0x0ED, 0x0403, 0x0EE, 0xFBFC, 0x0EF,
    0xFCFD, 0x0F0, 0xFBFA, 0x0F1, 0x0203, 0x0F2, 0xFCFB, 0x0F3, 0x0304, 0x0F4, 0xF810, 0x0F5,
    0xFF10, 0x0F6, 0xF008, 0x0F7, 0xFEFD, 0x0F8, 0xF7F6, 0x0F9, 0xF2F1, 0x0FA, 0xF3F4, 0x0FB,
    0xEDEC, 0x0FC, 0xF4F1, 0x0FD, 0xF5F6, 0x0FE, 0xF0F1, 0x0FF, 0xF9F8, 0xC80, 0x10F0, 0xC81,
    0xF2F3, 0xC82, 0xF7F9, 0xC83, 0xF6F5, 0xC84, 0xF0EF, 0xC85, 0xF4F5, 0xC86, 0xF6F7, 0xC87,
    0xFAF9, 0xC88, 0x0405, 0xC89, 0xF8F9, 0xC8A, 0xFAFB, 0xC8B, 0xF1F0, 0xC8C, 0xF4F3, 0xC8D,
    0xF1F2, 0xC8E, 0xF8E0, 0xC8F, 0xF8F7, 0xC90, 0xFDFC, 0xC91, 0xF8FA, 0xC92, 0xFAF6, 0xC93,
    0xEEEF, 0xC94, 0xF5F7, 0xC95, 0xFDFB, 0xC96, 0xF4F6, 0xC97, 0xFCFA, 0xC98, 0xECED, 0xC99,
    0xF0F3, 0xC9A, 0xF3F1, 0xC9B, 0xECEB, 0xC9C, 0xEDEE, 0xC9D, 0xF9F7, 0xC9E, 0x0420, 0xC9F,
    0xEBEA, 0xCA0, 0xF0F4, 0xCA1, 0xF3F5, 0xCA2, 0xFAF7, 0xCA3, 0x0301, 0xCA4, 0xF3F7, 0xCA5,
    0xF7F3, 0xCA6, 0xEFF0, 0xCA7, 0xF9F6, 0xCA8, 0xEFEE, 0xCA9, 0xF4F7, 0xCAA, 0x0504, 0xCAB,
    0xF5F4, 0xCAC, 0xF1F3, 0xCAD, 0xEBEE, 0xCAE, 0xF2F5, 0xCAF, 0xF3EF, 0xCB0, 0xF5F1, 0xCB1,
    0xF9F3, 0xCB2, 0xEDF0, 0xCB3, 0xEEF1, 0xCB4, 0xF6F9, 0xCB5, 0xF8FB, 0xCB6, 0xF010, 0xCB7,
    0xF2F6, 0xCB8, 0xF4ED, 0xCB9, 0xF7FB, 0xCBA, 0xF8F3, 0xCBB, 0xEDEB, 0xCBC, 0xF0F2, 0xCBD,
    0xF2F9, 0xCBE, 0xF8F1, 0xCBF, 0xFAFC, 0xCC0, 0xFBF8, 0xCC1, 0xF6F0, 0xCC2, 0xFAF8, 0xCC3,
    0x0103, 0xCC4, 0xF3F6, 0xCC5, 0xF4F9, 0xCC6, 0xF7F2, 0xCC7, 0x2004, 0xCC8, 0xF2F0, 0xCC9,
    0xF4F2, 0xCCA, 0xEEED, 0xCCB, 0xFCE0, 0xCCC, 0xEAE9, 0xCCD, 0xEAEB, 0xCCE, 0xF6F4, 0xCCF,
    0xFFFD, 0xCD0, 0xE9EA, 0xCD1, 0xF1F4, 0xCD2, 0xF6EF, 0xCD3, 0xF6F8, 0xCD4, 0xF8F6, 0xCD5,
    0xEFF2, 0xCD6, 0xEFF1, 0xCD7, 0xF7F1, 0xCD8, 0xFBFD, 0xCD9, 0xFEF6, 0xCDA, 0xFFF7, 0xCDB,
    0x0605, 0xCDC, 0xF0F5, 0xCDD, 0xF0FA, 0xCDE, 0xF1F9, 0xCDF, 0xF2FC, 0xCE0, 0xF7EE, 0xCE1,
    0xF7F5, 0xCE2, 0xF9FC, 0xCE3, 0xFAF5, 0xCE4, 0xFBF1, 0xCE5, 0xF1EF, 0xCE6, 0xF1FA, 0xCE7,
    0xF4F8, 0xCE8, 0xF7F0, 0xCE9, 0xF7F4, 0xCEA, 0xF7FC, 0xCEB, 0xF9FB, 0xCEC, 0xFAF1, 0xCED,
    0xFBF9, 0xCEE, 0xFDFF, 0xCEF, 0xE0FC, 0xCF0, 0xEBEC, 0xCF1, 0xEDEF, 0xCF2, 0xEFED, 0xCF3,
    0xF1F6, 0xCF4, 0xF2F7, 0xCF5, 0xF3EE, 0xCF6, 0xF3F8, 0xCF7, 0xF5F2, 0xCF8, 0xF8F2, 0xCF9,
    0xF9F1, 0xCFA, 0xF9F2, 0xCFB, 0xFBEF, 0xCFC, 0x00FD, 0xCFD, 0xECEE, 0xCFE, 0xF2EF, 0xCFF,
    0xF2F8, 0xD80, 0xF5F0, 0xD81, 0xF6F2, 0xD82, 0xFCF7, 0xD83, 0xFCF9, 0xD84, 0x0506, 0xD85,
    0xEEEC, 0xD86, 0xF0F6, 0xD87, 0xF2F4, 0xD88, 0xF6F1, 0xD89, 0xF8F5, 0xD8A, 0xF9F4, 0xD8B,
    0xFBF7, 0xD8C, 0x0503, 0xD8D, 0xEFEC, 0xD8E, 0xF3F0, 0xD8F, 0xF4F0, 0xD90, 0xF5F3, 0xD91,
    0xF6F3, 0xD92, 0xF7FA, 0xD93, 0x800A, 0xD94, 0x800B, 0xD95, 0x800C, 0xD96, 0x800D, 0xD97,
    0x800E, 0xD98, 0x800F, 0xD99, 0x8010, 0xD9A, 0x8011, 0xD9B, 0x8012, 0xD9C, 0x8013, 0xD9D,
    0x8014, 0xD9E, 0x8015, 0xD9F, 0x8016, 0xDA0, 0x8017, 0xDA1, 0x8018, 0xDA2, 0x8019, 0xDA3,
    0x801A, 0xDA4, 0x801B, 0xDA5, 0x801C, 0xDA6, 0x801D, 0xDA7, 0x801E, 0xDA8, 0x801F, 0xDA9,
    0x8020, 0xDAA, 0x8021, 0xDAB, 0x8022, 0xDAC, 0x8023, 0xDAD, 0x8024, 0xDAE, 0x8025, 0xDAF,
    0x8026, 0xDB0, 0x8027, 0xDB1, 0x8028, 0xDB2, 0x8029, 0xDB3, 0x802A, 0xDB4, 0x802B, 0xDB5,
    0x802C, 0xDB6, 0x802D, 0xDB7, 0x802E, 0xDB8, 0x802F, 0xDB9, 0x80FF, 0xDBA,
];

/// `GetByteContext` with checked `bytestream2_*` semantics.
struct ByteReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn bytes_left(&self) -> i32 {
        self.data.len() as i32 - self.pos as i32
    }

    fn tell(&self) -> i32 {
        self.pos as i32
    }

    /// `bytestream2_skip`.
    fn skip(&mut self, size: u32) {
        self.pos += (self.bytes_left().max(0) as u32).min(size) as usize;
    }

    /// `bytestream2_get_le32`.
    fn get_le32(&mut self) -> u32 {
        if self.data.len().saturating_sub(self.pos) < 4 {
            self.pos = self.data.len();
            return 0;
        }
        let v = u32::from_le_bytes([
            self.data[self.pos],
            self.data[self.pos + 1],
            self.data[self.pos + 2],
            self.data[self.pos + 3],
        ]);
        self.pos += 4;
        v
    }

    /// `bytestream2_peek_le16`.
    fn peek_le16(&self) -> u16 {
        if self.data.len().saturating_sub(self.pos) < 2 {
            return 0;
        }
        u16::from_le_bytes([self.data[self.pos], self.data[self.pos + 1]])
    }

    /// `bytestream2_seek(g, offset, SEEK_SET)`.
    fn seek_set(&mut self, offset: i32) {
        let clamped = offset.clamp(0, self.data.len() as i32);
        self.pos = clamped as usize;
    }
}

/// `PutByteContext` with checked `bytestream2_*` semantics: writes past the
/// end are dropped and latch `eof`.
struct ByteWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    eof: bool,
}

impl<'a> ByteWriter<'a> {
    fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            eof: false,
        }
    }

    fn bytes_left(&self) -> i32 {
        self.buf.len() as i32 - self.pos as i32
    }

    fn tell(&self) -> i32 {
        self.pos as i32
    }

    fn put_le16(&mut self, v: u16) {
        if !self.eof && self.buf.len() - self.pos >= 2 {
            self.buf[self.pos..self.pos + 2].copy_from_slice(&v.to_le_bytes());
            self.pos += 2;
        } else {
            self.eof = true;
        }
    }

    fn put_le32(&mut self, v: u32) {
        if !self.eof && self.buf.len() - self.pos >= 4 {
            self.buf[self.pos..self.pos + 4].copy_from_slice(&v.to_le_bytes());
            self.pos += 4;
        } else {
            self.eof = true;
        }
    }
}

/// `decompress()`: expand the token stream into the raster buffer.
fn decompress(gb: &mut ByteReader, _size: i32, pb: &mut ByteWriter, lut: &[u32; LUT_SIZE]) -> i32 {
    gb.skip(32);
    let mut cnt = 4i32;
    let mut a = gb.get_le32();
    let mut idx = a >> 20;
    let mut b = lut[2 * idx as usize];

    loop {
        if pb.bytes_left() <= 0 || pb.eof {
            return 0;
        }
        if (b & 0xFF00) != 0x8000 || (b & 0xFF) != 0 {
            if (b & 0xFF00) != 0x8000 {
                pb.put_le16(b as u16);
            } else {
                idx = 0;
                for _ in 0..(b & 0xFF) {
                    pb.put_le32(0);
                }
            }
            let mut c = b >> 16;
            if (c & 0xFF00) != 0 {
                let fill = lut[2 * idx as usize + 1];
                if (c & 0xF000) == 0x1000 {
                    pb.put_le16(fill as u16);
                } else {
                    pb.put_le32(fill);
                }
                c = (c >> 8) & 0x0F;
            }
            while c != 0 {
                a = a.wrapping_shl(4);
                cnt -= 1;
                if cnt == 0 {
                    if gb.bytes_left() <= 0 {
                        if a == 0 {
                            return 0;
                        }
                    } else {
                        let pos = gb.tell();
                        gb.seek_set(pos ^ 2);
                        let peek = u32::from(gb.peek_le16());
                        a = (a & 0xFFFF_0000) | peek;
                        gb.seek_set(pos + 2);
                    }
                    cnt = 4;
                }
                c -= 1;
            }
            idx = a >> 20;
            b = lut[2 * idx as usize];
            if b == 0 {
                return AVERROR_INVALIDDATA;
            }
            continue;
        }

        idx = 2;
        while idx != 0 {
            a = a.wrapping_shl(4);
            cnt -= 1;
            if cnt != 0 {
                idx -= 1;
                continue;
            }
            if gb.bytes_left() <= 0 {
                if a != 0 {
                    cnt = 4;
                    idx -= 1;
                    continue;
                }
                return 0;
            }
            let pos = gb.tell();
            gb.seek_set(pos ^ 2);
            let peek = u32::from(gb.peek_le16());
            a = (a & 0xFFFF_0000) | peek;
            gb.seek_set(pos + 2);
            cnt = 4;
            idx -= 1;
        }
        b = 0x40000 | (a >> 16);
    }
}

/// `fill_elements()`.
fn fill_elements(idx: u32, shift: u32, e0: &mut u32, e1: &mut u32) {
    let mut h = idx.wrapping_shl(32 - shift);
    let mut shift = shift;
    for j in 0..2u32 {
        for i in 0..43usize {
            let b = 4 * tb(i);
            if shift >= b
                && ((h & 0xFFF0_0000u32.wrapping_shl(12 - b)) >> 20) == u32::from(TABLE[2 * i + 1])
            {
                if TABLE[2 * i] >> 8 == 0x80 {
                    return;
                } else {
                    *e0 = (*e0 & 0xFFFFFF)
                        | ((((12u32).wrapping_add(b).wrapping_sub(shift)) | (0x40 << j)) << 22);
                    if j == 0 {
                        *e1 = u32::from(TABLE[2 * i]);
                        shift -= b;
                        h = h.wrapping_shl(b);
                    } else {
                        *e1 |= u32::from(TABLE[2 * i]) << 16;
                    }
                }
                break;
            }
        }
    }
}

/// `fill_lut()`.
fn fill_lut(lut: &mut [u32; LUT_SIZE]) {
    for i in (1..TABLE.len()).step_by(2) {
        let a = u32::from(TABLE[i]);
        let b = tb(i >> 1);
        let mut c = (b << 16) | u32::from(TABLE[i - 1]);
        let d = 4 * (3i64 - i64::from(b));
        if d <= 0 {
            lut[2 * a as usize] = c;
            lut[2 * a as usize + 1] = 0;
        } else {
            for j in 0..(1u32 << d) {
                let mut f = 0xFFFF_FFFFu32;
                c &= 0xFFFFFF;
                if (c & 0xFF00) != 0x8000 {
                    fill_elements(j, d as u32, &mut c, &mut f);
                }
                lut[2 * a as usize + 2 * j as usize] = c;
                lut[2 * a as usize + 2 * j as usize + 1] = f;
            }
        }
    }

    for i in (0..32).step_by(2) {
        lut[i] = 0x68000;
        lut[i + 1] = 0;
    }
}

/// First `vertical_predict()` call: predict row 0 from the initial line
/// (`memset(initial_line, 0x80)`, i.e. the word `0x80808080` on the
/// little-endian oracle).
fn vertical_predict_top(dst: &mut [u8], src_word: u32, stride: usize, height: usize) {
    let stride4 = stride >> 2;
    for row in 0..height {
        for j in 0..stride4 {
            let i = row * stride4 + j;
            let old = read_u32_le(dst, i);
            let v = ((src_word >> 3).wrapping_add(0x3F3F_3F3F & old) << 3) & 0xFCFC_FCFC;
            write_u32_le(dst, i, v);
        }
    }
}

/// Second `vertical_predict()` call: `src` is the previous (already
/// predicted) row of the same buffer.
fn vertical_predict_inplace(dst: &mut [u8], offset: usize, stride: usize, height: usize) {
    let stride4 = stride >> 2;
    let mut d = offset >> 2;
    for _ in 0..height {
        for j in 0..stride4 {
            let prev = read_u32_le(dst, d + j - stride4);
            let old = read_u32_le(dst, d + j);
            let v = ((prev >> 3).wrapping_add(0x3F3F_3F3F & old) << 3) & 0xFCFC_FCFC;
            write_u32_le(dst, d + j, v);
        }
        d += stride4;
    }
}

/// `AV_RL32` at word index `i` (the oracle is little-endian).
fn read_u32_le(buf: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([buf[4 * i], buf[4 * i + 1], buf[4 * i + 2], buf[4 * i + 3]])
}

/// `AV_WL32` at word index `i`.
fn write_u32_le(buf: &mut [u8], i: usize, v: u32) {
    buf[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
}

/// ProSumer decoder (`ff_prosumer_decoder`).
#[derive(Debug)]
pub struct ProsumerDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    stride: usize,
    size: usize,
    lut: Box<[u32; LUT_SIZE]>,
    discard_damaged_percentage: i32,
}

impl Default for ProsumerDecoder {
    fn default() -> Self {
        let mut lut = Box::new([0u32; LUT_SIZE]);
        fill_lut(&mut lut);
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            stride: 0,
            size: 0,
            lut,
            discard_damaged_percentage: DEFAULT_DISCARD_DAMAGED_PERCENTAGE,
        }
    }
}

impl ProsumerDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Mirror of the `discard_damaged_percentage` codec AVOption.
    pub fn set_discard_damaged_percentage(&mut self, value: i32) {
        self.discard_damaged_percentage = value.clamp(0, 100);
    }

    fn decode_frame(&mut self, pkt: &AVPacket) -> Result<AVFrame, i32> {
        let data = pkt.data();
        if data.len() <= 32 {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut gb = ByteReader::new(data);
        let mut decbuffer = vec![0u8; self.size];
        let mut pb = ByteWriter::new(&mut decbuffer);

        let ret = decompress(
            &mut gb,
            i32::from_le_bytes([data[28], data[29], data[30], data[31]]) >> 1,
            &mut pb,
            &self.lut,
        );
        if ret < 0 {
            return Err(ret);
        }
        let bytes_left = pb.bytes_left();
        if i64::from(bytes_left)
            > self.size as i64 * i64::from(self.discard_damaged_percentage) / 100
        {
            return Err(AVERROR_INVALIDDATA);
        }
        let tell = pb.tell() as usize;
        let left = bytes_left.max(0) as usize;
        drop(pb);
        decbuffer[tell..tell + left].fill(0);

        // vertical_predict(decbuffer, 0, initial_line, stride, 1) then
        // vertical_predict(decbuffer, stride, decbuffer, stride, height - 1).
        vertical_predict_top(&mut decbuffer, 0x8080_8080, self.stride, 1);
        if self.height > 1 {
            vertical_predict_inplace(
                &mut decbuffer,
                self.stride,
                self.stride,
                self.height as usize - 1,
            );
        }

        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w / 4;
        let mut y_plane = vec![0u8; w * h];
        let mut u_plane = vec![0u8; cw * h];
        let mut v_plane = vec![0u8; cw * h];
        for i in (0..h).rev() {
            let mut src = (h - 1 - i) * self.stride;
            let yrow = &mut y_plane[i * w..(i + 1) * w];
            let urow = &mut u_plane[i * cw..(i + 1) * cw];
            let vrow = &mut v_plane[i * cw..(i + 1) * cw];
            let mut yp = 0usize;
            let mut up = 0usize;
            let mut vp = 0usize;
            let mut j = 0usize;
            while j < w {
                urow[up] = decbuffer[src];
                up += 1;
                yrow[yp] = decbuffer[src + 1];
                yp += 1;
                vrow[vp] = decbuffer[src + 2];
                vp += 1;
                yrow[yp] = decbuffer[src + 3];
                yp += 1;

                urow[up] = decbuffer[src + 4];
                up += 1;
                yrow[yp] = decbuffer[src + 5];
                yp += 1;
                vrow[vp] = decbuffer[src + 6];
                vp += 1;
                yrow[yp] = decbuffer[src + 7];
                yp += 1;

                for k in 8..12 {
                    yrow[yp] = decbuffer[src + k];
                    yp += 1;
                }
                src += 12;
                j += 8;
            }
        }

        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV411P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = w as i32;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&y_plane));
        frame.buf[1] = Some(AVBuffer::from_bytes(&u_plane));
        frame.buf[2] = Some(AVBuffer::from_bytes(&v_plane));
        Ok(frame)
    }
}

impl Decoder for ProsumerDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 || par.width % 8 != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.stride = (3 * ((par.width + 7) & !7) / 2) as usize;
        self.size = self.height as usize * self.stride;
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
                let frame = self.decode_frame(pkt)?;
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

    fn flush(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_PROSUMER
    }

    fn name(&self) -> &'static str {
        "prosumer"
    }
}
