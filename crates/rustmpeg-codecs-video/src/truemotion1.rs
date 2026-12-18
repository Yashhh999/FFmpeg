//! Duck TrueMotion 1.0 decoder - literal port of
//! `libavcodec/truemotion1.c` (release/9.1) plus `truemotion1data.h`.
//!
//! Only the 16-bit TM1 path is implemented upstream (RGB555 output); the
//! 24-bit path (`ALGO_RGB24H`, 0RGB32/BGR0 output) is ported as well.
//! Inter frames predict from the previous frame, so the decoder keeps the
//! last decoded canvas across packets (upstream `ff_reget_buffer` copy-on-
//! write semantics).

use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TRUEMOTION1;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

/// `AV_PIX_FMT_0RGB32` on a little-endian host (`AV_PIX_FMT_BGR0`).
const AV_PIX_FMT_BGR0: i32 = 121;

const FLAG_SPRITE: i32 = 32;
const FLAG_KEYFRAME: i32 = 16;
const FLAG_INTERFRAME: i32 = 8;
const FLAG_INTERPOLATED: i32 = 4;

const ALGO_NOP: i32 = 0;
const ALGO_RGB16V: i32 = 1;
const ALGO_RGB16H: i32 = 2;
const ALGO_RGB24H: i32 = 3;

const BLOCK_2X2: i32 = 0;
const BLOCK_2X4: i32 = 1;
const BLOCK_4X2: i32 = 2;
const BLOCK_4X4: i32 = 3;

#[derive(Clone, Copy)]
struct CompType {
    algorithm: i32,
    block_width: i32,
    block_height: i32,
    block_type: i32,
}

const fn ct(algorithm: i32, bw: i32, bh: i32, bt: i32) -> CompType {
    CompType {
        algorithm,
        block_width: bw,
        block_height: bh,
        block_type: bt,
    }
}

/// `compression_types[17]`.
const COMPRESSION_TYPES: [CompType; 17] = [
    ct(ALGO_NOP, 0, 0, 0),
    ct(ALGO_RGB16V, 4, 4, BLOCK_4X4),
    ct(ALGO_RGB16H, 4, 4, BLOCK_4X4),
    ct(ALGO_RGB16V, 4, 2, BLOCK_4X2),
    ct(ALGO_RGB16H, 4, 2, BLOCK_4X2),
    ct(ALGO_RGB16V, 2, 4, BLOCK_2X4),
    ct(ALGO_RGB16H, 2, 4, BLOCK_2X4),
    ct(ALGO_RGB16V, 2, 2, BLOCK_2X2),
    ct(ALGO_RGB16H, 2, 2, BLOCK_2X2),
    ct(ALGO_NOP, 4, 4, BLOCK_4X4),
    ct(ALGO_RGB24H, 4, 4, BLOCK_4X4),
    ct(ALGO_NOP, 4, 2, BLOCK_4X2),
    ct(ALGO_RGB24H, 4, 2, BLOCK_4X2),
    ct(ALGO_NOP, 2, 4, BLOCK_2X4),
    ct(ALGO_RGB24H, 2, 4, BLOCK_2X4),
    ct(ALGO_NOP, 2, 2, BLOCK_2X2),
    ct(ALGO_RGB24H, 2, 2, BLOCK_2X2),
];

/// Delta table sets (`ydts`/`cdts`/`fat_ydts`/`fat_cdts`, NULL at index 4).
const YDTS: [&[i16; 8]; 4] = [&YDT1, &YDT2, &YDT3, &YDT4];
const CDTS: [&[i16; 8]; 4] = [&CDT1, &CDT1, &CDT2, &CDT3];
const FAT_YDTS: [&[i16; 8]; 4] = [&FAT_YDT3, &FAT_YDT3, &FAT_YDT3, &FAT_YDT4];
const FAT_CDTS: [&[i16; 8]; 4] = [&FAT_CDT2, &FAT_CDT2, &FAT_CDT2, &FAT_YDT4];
const TABLES: [&[u8]; 3] = [PC_TBL2, PC_TBL3, PC_TBL4];

/// Bounds-checked byte fetch (C reads the zero-padded packet buffer).
#[inline]
fn byte_at(buf: &[u8], pos: usize) -> u8 {
    buf.get(pos).copied().unwrap_or(0)
}

/// `AV_RL16`.
#[inline]
fn rl16(buf: &[u8], pos: usize) -> u16 {
    u16::from(byte_at(buf, pos)) | (u16::from(byte_at(buf, pos + 1)) << 8)
}

/// Read a native-endian u32 from a byte line (C casts to `unsigned int *`).
#[inline]
fn u32_at(line: &[u8], idx: usize) -> u32 {
    let p = idx * 4;
    u32::from_le_bytes([
        *line.get(p).unwrap_or(&0),
        *line.get(p + 1).unwrap_or(&0),
        *line.get(p + 2).unwrap_or(&0),
        *line.get(p + 3).unwrap_or(&0),
    ])
}

#[inline]
fn put_u32(line: &mut [u8], idx: usize, v: u32) {
    let p = idx * 4;
    if p + 4 <= line.len() {
        line[p..p + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// LE-host `make_ydt15_entry` (`p1` = high nibble, `p2` = low nibble).
fn make_ydt15_entry(p1: usize, p2: usize, ydt: &[i16; 8]) -> i32 {
    let mut lo = i32::from(ydt[p1]);
    lo = lo
        .wrapping_add(lo.wrapping_mul(32))
        .wrapping_add(lo.wrapping_mul(1024));
    let mut hi = i32::from(ydt[p2]);
    hi = hi
        .wrapping_add(hi.wrapping_mul(32))
        .wrapping_add(hi.wrapping_mul(1024));
    lo.wrapping_add(hi.wrapping_mul(1 << 16)).wrapping_mul(2)
}

fn make_cdt15_entry(p1: usize, p2: usize, cdt: &[i16; 8]) -> i32 {
    let b = i32::from(cdt[p2]);
    let r = i32::from(cdt[p1]).wrapping_mul(1024);
    let lo = b.wrapping_add(r);
    lo.wrapping_add(lo.wrapping_mul(1 << 16)).wrapping_mul(2)
}

fn make_ydt16_entry(p1: usize, p2: usize, ydt: &[i16; 8]) -> i32 {
    let mut lo = i32::from(ydt[p1]);
    lo = lo.wrapping_add(lo << 6).wrapping_add(lo << 11);
    let mut hi = i32::from(ydt[p2]);
    hi = hi.wrapping_add(hi << 6).wrapping_add(hi << 11);
    lo.wrapping_add(hi << 16) << 1
}

fn make_cdt16_entry(p1: usize, p2: usize, cdt: &[i16; 8]) -> i32 {
    let b = i32::from(cdt[p2]);
    let r = i32::from(cdt[p1]) << 11;
    let lo = b.wrapping_add(r);
    lo.wrapping_add(lo.wrapping_mul(1 << 16)).wrapping_mul(2)
}

fn make_ydt24_entry(p1: usize, p2: usize, ydt: &[i16; 8]) -> i32 {
    let lo = i32::from(ydt[p1]);
    let hi = i32::from(ydt[p2]);
    lo.wrapping_add(hi << 8)
        .wrapping_add(hi << 16)
        .wrapping_mul(2)
}

fn make_cdt24_entry(p1: usize, p2: usize, cdt: &[i16; 8]) -> i32 {
    let b = i32::from(cdt[p2]);
    let r = i32::from(cdt[p1]) << 16;
    b.wrapping_add(r).wrapping_mul(2)
}

/// Per-frame decoding state; `index`/`index_stream_index` mirror the C locals
/// and the `GET_NEXT_INDEX`/`INC_INDEX` macros return an error to stop
/// decoding (C `return`s from the void decoder).
struct TmState<'a> {
    buf: &'a [u8],
    mb_change_bits: usize,
    index_stream: usize,
    index_stream_size: usize,
    index_stream_index: usize,
    index: usize,
    vert_pred: Vec<u32>,
    y_pred: &'a [u32; 1024],
    c_pred: &'a [u32; 1024],
    fat_y_pred: &'a [u32; 1024],
    fat_c_pred: &'a [u32; 1024],
}

impl TmState<'_> {
    fn get_next_index(&mut self) -> Result<(), ()> {
        if self.index_stream_index >= self.index_stream_size {
            return Err(());
        }
        self.index = byte_at(self.buf, self.index_stream + self.index_stream_index) as usize * 4;
        self.index_stream_index += 1;
        Ok(())
    }

    fn inc_index(&mut self) -> Result<(), ()> {
        if self.index >= 1023 {
            return Err(());
        }
        self.index += 1;
        Ok(())
    }

    fn apply_c(&mut self, horiz_pred: &mut u32) -> Result<(), ()> {
        let mut predictor_pair = self.c_pred[self.index];
        *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
        if predictor_pair & 1 != 0 {
            self.get_next_index()?;
            if self.index == 0 {
                self.get_next_index()?;
                predictor_pair = self.c_pred[self.index];
                *horiz_pred = horiz_pred.wrapping_add((predictor_pair >> 1).wrapping_mul(5));
                if predictor_pair & 1 != 0 {
                    self.get_next_index()?;
                } else {
                    self.inc_index()?;
                }
            }
        } else {
            self.inc_index()?;
        }
        Ok(())
    }

    fn apply_y(&mut self, horiz_pred: &mut u32) -> Result<(), ()> {
        let mut predictor_pair = self.y_pred[self.index];
        *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
        if predictor_pair & 1 != 0 {
            self.get_next_index()?;
            if self.index == 0 {
                self.get_next_index()?;
                predictor_pair = self.y_pred[self.index];
                *horiz_pred = horiz_pred.wrapping_add((predictor_pair >> 1).wrapping_mul(5));
                if predictor_pair & 1 != 0 {
                    self.get_next_index()?;
                } else {
                    self.inc_index()?;
                }
            }
        } else {
            self.inc_index()?;
        }
        Ok(())
    }

    fn apply_c24(&mut self, horiz_pred: &mut u32) -> Result<(), ()> {
        let mut predictor_pair = self.c_pred[self.index];
        *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
        if predictor_pair & 1 != 0 {
            self.get_next_index()?;
            if self.index == 0 {
                self.get_next_index()?;
                predictor_pair = self.fat_c_pred[self.index];
                *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
                if predictor_pair & 1 != 0 {
                    self.get_next_index()?;
                } else {
                    self.inc_index()?;
                }
            }
        } else {
            self.inc_index()?;
        }
        Ok(())
    }

    fn apply_y24(&mut self, horiz_pred: &mut u32) -> Result<(), ()> {
        let mut predictor_pair = self.y_pred[self.index];
        *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
        if predictor_pair & 1 != 0 {
            self.get_next_index()?;
            if self.index == 0 {
                self.get_next_index()?;
                predictor_pair = self.fat_y_pred[self.index];
                *horiz_pred = horiz_pred.wrapping_add(predictor_pair >> 1);
                if predictor_pair & 1 != 0 {
                    self.get_next_index()?;
                } else {
                    self.inc_index()?;
                }
            }
        } else {
            self.inc_index()?;
        }
        Ok(())
    }

    fn output_pixel_pair(
        &mut self,
        line: &mut [u8],
        vert_idx: &mut usize,
        pix_idx: &mut usize,
        horiz_pred: u32,
    ) {
        let val = self.vert_pred[*vert_idx].wrapping_add(horiz_pred);
        put_u32(line, *pix_idx, val);
        self.vert_pred[*vert_idx] = val;
        *vert_idx += 1;
        *pix_idx += 1;
    }
}

/// Duck TrueMotion 1 decoder.
pub struct TrueMotion1Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    pix_fmt: i32,
    stride: usize,
    canvas: Vec<u8>,
    flags: i32,
    ydt: [i16; 8],
    cdt: [i16; 8],
    fat_ydt: [i16; 8],
    fat_cdt: [i16; 8],
    y_predictor_table: [u32; 1024],
    c_predictor_table: [u32; 1024],
    fat_y_predictor_table: [u32; 1024],
    fat_c_predictor_table: [u32; 1024],
    compression: i32,
    block_type: i32,
    block_width: i32,
    block_height: i32,
    last_deltaset: i32,
    last_vectable: i32,
    mb_change_bits: usize,
    mb_change_bits_row_size: usize,
    index_stream: usize,
    index_stream_size: i64,
}

impl Default for TrueMotion1Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            pix_fmt: 0,
            stride: 0,
            canvas: Vec::new(),
            flags: 0,
            ydt: [0; 8],
            cdt: [0; 8],
            fat_ydt: [0; 8],
            fat_cdt: [0; 8],
            y_predictor_table: [0; 1024],
            c_predictor_table: [0; 1024],
            fat_y_predictor_table: [0; 1024],
            fat_c_predictor_table: [0; 1024],
            compression: 0,
            block_type: 0,
            block_width: 0,
            block_height: 0,
            last_deltaset: 0,
            last_vectable: 0,
            mb_change_bits: 0,
            mb_change_bits_row_size: 0,
            index_stream: 0,
            index_stream_size: 0,
        }
    }
}

impl TrueMotion1Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn select_delta_tables(&mut self, delta_table_index: i32) {
        if delta_table_index > 3 || delta_table_index < 0 {
            return;
        }
        let i = delta_table_index as usize;
        self.ydt.copy_from_slice(YDTS[i]);
        self.cdt.copy_from_slice(CDTS[i]);
        self.fat_ydt.copy_from_slice(FAT_YDTS[i]);
        self.fat_cdt.copy_from_slice(FAT_CDTS[i]);
        for k in 0..8 {
            self.ydt[k] &= -2i16;
            self.ydt[k] /= 2;
        }
    }

    fn gen_vector_table15(&mut self, sel_vector_table: &[u8]) {
        let mut sp = 0usize;
        let mut i = 0;
        while i < 1024 {
            let len = (byte_at(sel_vector_table, sp) / 2) as usize;
            sp += 1;
            let mut j = 0;
            while j < len {
                let delta_pair = byte_at(sel_vector_table, sp);
                sp += 1;
                self.y_predictor_table[i + j] = 0xffff_fffe
                    & make_ydt15_entry(
                        (delta_pair >> 4) as usize,
                        (delta_pair & 0xf) as usize,
                        &self.ydt,
                    ) as u32;
                self.c_predictor_table[i + j] = 0xffff_fffe
                    & make_cdt15_entry(
                        (delta_pair >> 4) as usize,
                        (delta_pair & 0xf) as usize,
                        &self.cdt,
                    ) as u32;
                j += 1;
            }
            if j > 0 {
                self.y_predictor_table[i + j - 1] |= 1;
                self.c_predictor_table[i + j - 1] |= 1;
            }
            i += 4;
        }
    }

    fn gen_vector_table16(&mut self, sel_vector_table: &[u8]) {
        let mut sp = 0usize;
        let mut i = 0;
        while i < 1024 {
            let len = (byte_at(sel_vector_table, sp) / 2) as usize;
            sp += 1;
            let mut j = 0;
            while j < len {
                let delta_pair = byte_at(sel_vector_table, sp);
                sp += 1;
                self.y_predictor_table[i + j] = 0xffff_fffe
                    & make_ydt16_entry(
                        (delta_pair >> 4) as usize,
                        (delta_pair & 0xf) as usize,
                        &self.ydt,
                    ) as u32;
                self.c_predictor_table[i + j] = 0xffff_fffe
                    & make_cdt16_entry(
                        (delta_pair >> 4) as usize,
                        (delta_pair & 0xf) as usize,
                        &self.cdt,
                    ) as u32;
                j += 1;
            }
            if j > 0 {
                self.y_predictor_table[i + j - 1] |= 1;
                self.c_predictor_table[i + j - 1] |= 1;
            }
            i += 4;
        }
    }

    fn gen_vector_table24(&mut self, sel_vector_table: &[u8]) {
        let mut sp = 0usize;
        let mut i = 0;
        while i < 1024 {
            let len = (byte_at(sel_vector_table, sp) / 2) as usize;
            sp += 1;
            let mut j = 0;
            while j < len {
                let delta_pair = byte_at(sel_vector_table, sp);
                sp += 1;
                let p1 = (delta_pair >> 4) as usize;
                let p2 = (delta_pair & 0xf) as usize;
                self.y_predictor_table[i + j] =
                    0xffff_fffe & make_ydt24_entry(p1, p2, &self.ydt) as u32;
                self.c_predictor_table[i + j] =
                    0xffff_fffe & make_cdt24_entry(p1, p2, &self.cdt) as u32;
                self.fat_y_predictor_table[i + j] =
                    0xffff_fffe & make_ydt24_entry(p1, p2, &self.fat_ydt) as u32;
                self.fat_c_predictor_table[i + j] =
                    0xffff_fffe & make_cdt24_entry(p1, p2, &self.fat_cdt) as u32;
                j += 1;
            }
            if j > 0 {
                self.y_predictor_table[i + j - 1] |= 1;
                self.c_predictor_table[i + j - 1] |= 1;
                self.fat_y_predictor_table[i + j - 1] |= 1;
                self.fat_c_predictor_table[i + j - 1] |= 1;
            }
            i += 4;
        }
    }

    /// `truemotion1_decode_header`: returns the header size.
    fn decode_header(&mut self, buf: &[u8]) -> Result<usize, i32> {
        let size = buf.len();
        let b0 = byte_at(buf, 0);
        let header_size = (((b0 >> 5) | (b0 << 3)) & 0x7f) as usize;
        if b0 < 0x10 {
            return Err(AVERROR_INVALIDDATA);
        }
        if header_size + 1 > size {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut hb = [0u8; 128];
        for i in 1..header_size {
            hb[i - 1] = byte_at(buf, i) ^ byte_at(buf, i + 1);
        }
        let compression = i32::from(hb[0]);
        let deltaset = i32::from(hb[1]);
        let vectable = i32::from(hb[2]);
        let ysize = i32::from(rl16(&hb, 3));
        let xsize = i32::from(rl16(&hb, 5));
        let version = hb[9];
        let header_type = i32::from(hb[10]);
        let flags = i32::from(hb[11]);

        if version >= 2 {
            if header_type > 3 {
                return Err(AVERROR_INVALIDDATA);
            } else if header_type == 2 || header_type == 3 {
                self.flags = flags;
                if self.flags & FLAG_INTERFRAME == 0 {
                    self.flags |= FLAG_KEYFRAME;
                }
            } else {
                self.flags = FLAG_KEYFRAME;
            }
        } else {
            self.flags = FLAG_KEYFRAME;
        }

        if self.flags & FLAG_SPRITE != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        let mut w = xsize;
        let h = ysize;
        if header_type < 2 && w < 213 && h >= 176 {
            self.flags |= FLAG_INTERPOLATED;
        }

        if compression >= 17 {
            return Err(AVERROR_INVALIDDATA);
        }

        if deltaset != self.last_deltaset || vectable != self.last_vectable {
            self.select_delta_tables(deltaset);
        }

        let sel_vector_table: &[u8] = if (compression & 1) != 0 && header_type != 0 {
            PC_TBL2
        } else if vectable > 0 && vectable < 4 {
            TABLES[(vectable - 1) as usize]
        } else {
            return Err(AVERROR_INVALIDDATA);
        };

        let ctype = COMPRESSION_TYPES[compression as usize];
        let (new_pix_fmt, width_shift) = if ctype.algorithm == ALGO_RGB24H {
            (AV_PIX_FMT_BGR0, 1)
        } else {
            (AV_PIX_FMT_RGB555, 0)
        };
        w >>= width_shift;
        if w & 1 != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        if h & 3 != 0 {
            return Err(AVERROR_PATCHWELCOME);
        }
        // av_image_check_size (ff_set_dimensions): reject absurd dimensions
        // before allocating the canvas.
        {
            let wi = i64::from(w);
            let hi = i64::from(h);
            let stride = 8 * wi + 1024;
            if wi <= 0
                || hi <= 0
                || stride >= i64::from(i32::MAX)
                || stride * (hi + 128) >= i64::from(i32::MAX)
            {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        self.width = w;
        self.height = h;
        self.pix_fmt = new_pix_fmt;
        let bpp = if new_pix_fmt == AV_PIX_FMT_BGR0 { 4 } else { 2 };
        self.stride = (w as usize * bpp + 31) & !31;
        let want = self.stride * h as usize;
        if self.canvas.len() != want {
            self.canvas = vec![0u8; want];
        }

        self.mb_change_bits_row_size = (((self.width >> (2 - width_shift)) + 7) >> 3) as usize;

        if deltaset != self.last_deltaset || vectable != self.last_vectable {
            if ctype.algorithm == ALGO_RGB24H {
                self.gen_vector_table24(sel_vector_table);
            } else if self.pix_fmt == AV_PIX_FMT_RGB555 {
                self.gen_vector_table15(sel_vector_table);
            } else {
                self.gen_vector_table16(sel_vector_table);
            }
        }

        self.mb_change_bits = header_size;
        if self.flags & FLAG_KEYFRAME != 0 {
            self.index_stream = self.mb_change_bits;
            if i64::from(self.width) * i64::from(self.height) / 2048 + header_size as i64
                > size as i64
            {
                return Err(AVERROR_INVALIDDATA);
            }
        } else {
            self.index_stream =
                self.mb_change_bits + self.mb_change_bits_row_size * (self.height as usize >> 2);
        }
        self.index_stream_size = size as i64 - self.index_stream as i64;

        self.last_deltaset = deltaset;
        self.last_vectable = vectable;
        self.compression = compression;
        self.block_width = ctype.block_width;
        self.block_height = ctype.block_height;
        self.block_type = ctype.block_type;
        Ok(header_size)
    }

    fn decode_16bit(&mut self, cur: &mut [u8], buf: &[u8]) {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = self.stride;
        let keyframe = self.flags & FLAG_KEYFRAME != 0;
        let block_width = self.block_width;
        let block_type = self.block_type;
        let mut st = TmState {
            buf,
            mb_change_bits: self.mb_change_bits,
            index_stream: self.index_stream,
            index_stream_size: self.index_stream_size.max(0) as usize,
            index_stream_index: 0,
            index: 0,
            vert_pred: vec![0u32; width],
            y_pred: &self.y_predictor_table,
            c_pred: &self.c_predictor_table,
            fat_y_pred: &self.fat_y_predictor_table,
            fat_c_pred: &self.fat_c_predictor_table,
        };
        if st.get_next_index().is_err() {
            return;
        }
        let mut mb_change_bits = st.mb_change_bits;
        for y in 0..height {
            let mut horiz_pred: u32 = 0;
            let mut pix_idx = 0usize;
            let mut vert_idx = 0usize;
            let mut mb_change_index = 0usize;
            let mut mb_change_byte = if keyframe {
                0
            } else {
                byte_at(buf, mb_change_bits)
            };
            if !keyframe {
                mb_change_index += 1;
            }
            let mut mb_change_byte_mask: u8 = 0x01;
            let mut pixels_left = width as i32;
            let line = &mut cur[y * stride..(y + 1) * stride];
            while pixels_left > 0 {
                if keyframe || (mb_change_byte & mb_change_byte_mask) == 0 {
                    let mut failed = false;
                    match y & 3 {
                        0 => {
                            if block_width == 2 {
                                for _ in 0..2 {
                                    if st.apply_c(&mut horiz_pred).is_err()
                                        || st.apply_y(&mut horiz_pred).is_err()
                                    {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            } else {
                                if st.apply_c(&mut horiz_pred).is_err() {
                                    failed = true;
                                } else if st.apply_y(&mut horiz_pred).is_err() {
                                    failed = true;
                                } else {
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                    if st.apply_y(&mut horiz_pred).is_err() {
                                        failed = true;
                                    } else {
                                        st.output_pixel_pair(
                                            line,
                                            &mut vert_idx,
                                            &mut pix_idx,
                                            horiz_pred,
                                        );
                                    }
                                }
                            }
                        }
                        1 | 3 => {
                            for _ in 0..2 {
                                if st.apply_y(&mut horiz_pred).is_err() {
                                    failed = true;
                                    break;
                                }
                                st.output_pixel_pair(line, &mut vert_idx, &mut pix_idx, horiz_pred);
                            }
                        }
                        _ => {
                            if block_type == BLOCK_2X2 || block_type == BLOCK_4X2 {
                                let n = 2;
                                for k in 0..n {
                                    if k == 0 || block_type == BLOCK_2X2 {
                                        if st.apply_c(&mut horiz_pred).is_err() {
                                            failed = true;
                                            break;
                                        }
                                    }
                                    if st.apply_y(&mut horiz_pred).is_err() {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            } else {
                                for _ in 0..2 {
                                    if st.apply_y(&mut horiz_pred).is_err() {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            }
                        }
                    }
                    if failed {
                        return;
                    }
                } else {
                    // skip (copy) four pixels, but reassign horiz predictor
                    let v = u32_at(line, pix_idx);
                    if vert_idx < st.vert_pred.len() {
                        st.vert_pred[vert_idx] = v;
                    }
                    vert_idx += 1;
                    pix_idx += 1;
                    horiz_pred = u32_at(line, pix_idx)
                        .wrapping_sub(st.vert_pred.get(vert_idx).copied().unwrap_or(0));
                    let v = u32_at(line, pix_idx);
                    if vert_idx < st.vert_pred.len() {
                        st.vert_pred[vert_idx] = v;
                    }
                    vert_idx += 1;
                    pix_idx += 1;
                }
                if !keyframe {
                    mb_change_byte_mask <<= 1;
                    if mb_change_byte_mask == 0 {
                        mb_change_byte = byte_at(buf, mb_change_bits + mb_change_index);
                        mb_change_index += 1;
                        mb_change_byte_mask = 0x01;
                    }
                }
                pixels_left -= 4;
            }
            if (y + 1) & 3 == 0 {
                mb_change_bits += self.mb_change_bits_row_size;
            }
        }
    }

    fn decode_24bit(&mut self, cur: &mut [u8], buf: &[u8]) {
        let width = self.width as usize;
        let height = self.height as usize;
        let stride = self.stride;
        let keyframe = self.flags & FLAG_KEYFRAME != 0;
        let block_width = self.block_width;
        let block_type = self.block_type;
        let mut st = TmState {
            buf,
            mb_change_bits: self.mb_change_bits,
            index_stream: self.index_stream,
            index_stream_size: self.index_stream_size.max(0) as usize,
            index_stream_index: 0,
            index: 0,
            vert_pred: vec![0u32; width],
            y_pred: &self.y_predictor_table,
            c_pred: &self.c_predictor_table,
            fat_y_pred: &self.fat_y_predictor_table,
            fat_c_pred: &self.fat_c_predictor_table,
        };
        if st.get_next_index().is_err() {
            return;
        }
        let mut mb_change_bits = st.mb_change_bits;
        for y in 0..height {
            let mut horiz_pred: u32 = 0;
            let mut pix_idx = 0usize;
            let mut vert_idx = 0usize;
            let mut mb_change_index = 0usize;
            let mut mb_change_byte = byte_at(buf, mb_change_bits);
            mb_change_index += 1;
            let mut mb_change_byte_mask: u8 = 0x01;
            let mut pixels_left = width as i32;
            let line = &mut cur[y * stride..(y + 1) * stride];
            while pixels_left > 0 {
                if keyframe || (mb_change_byte & mb_change_byte_mask) == 0 {
                    let mut failed = false;
                    match y & 3 {
                        0 => {
                            if block_width == 2 {
                                for _ in 0..2 {
                                    if st.apply_c24(&mut horiz_pred).is_err()
                                        || st.apply_y24(&mut horiz_pred).is_err()
                                    {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            } else {
                                if st.apply_c24(&mut horiz_pred).is_err() {
                                    failed = true;
                                } else if st.apply_y24(&mut horiz_pred).is_err() {
                                    failed = true;
                                } else {
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                    if st.apply_y24(&mut horiz_pred).is_err() {
                                        failed = true;
                                    } else {
                                        st.output_pixel_pair(
                                            line,
                                            &mut vert_idx,
                                            &mut pix_idx,
                                            horiz_pred,
                                        );
                                    }
                                }
                            }
                        }
                        1 | 3 => {
                            for _ in 0..2 {
                                if st.apply_y24(&mut horiz_pred).is_err() {
                                    failed = true;
                                    break;
                                }
                                st.output_pixel_pair(line, &mut vert_idx, &mut pix_idx, horiz_pred);
                            }
                        }
                        _ => {
                            if block_type == BLOCK_2X2 || block_type == BLOCK_4X2 {
                                for k in 0..2 {
                                    if k == 0 || block_type == BLOCK_2X2 {
                                        if st.apply_c24(&mut horiz_pred).is_err() {
                                            failed = true;
                                            break;
                                        }
                                    }
                                    if st.apply_y24(&mut horiz_pred).is_err() {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            } else {
                                for _ in 0..2 {
                                    if st.apply_y24(&mut horiz_pred).is_err() {
                                        failed = true;
                                        break;
                                    }
                                    st.output_pixel_pair(
                                        line,
                                        &mut vert_idx,
                                        &mut pix_idx,
                                        horiz_pred,
                                    );
                                }
                            }
                        }
                    }
                    if failed {
                        return;
                    }
                } else {
                    let v = u32_at(line, pix_idx);
                    if vert_idx < st.vert_pred.len() {
                        st.vert_pred[vert_idx] = v;
                    }
                    vert_idx += 1;
                    pix_idx += 1;
                    horiz_pred = u32_at(line, pix_idx)
                        .wrapping_sub(st.vert_pred.get(vert_idx).copied().unwrap_or(0));
                    let v = u32_at(line, pix_idx);
                    if vert_idx < st.vert_pred.len() {
                        st.vert_pred[vert_idx] = v;
                    }
                    vert_idx += 1;
                    pix_idx += 1;
                }
                if !keyframe {
                    mb_change_byte_mask <<= 1;
                    if mb_change_byte_mask == 0 {
                        mb_change_byte = byte_at(buf, mb_change_bits + mb_change_index);
                        mb_change_index += 1;
                        mb_change_byte_mask = 0x01;
                    }
                }
                pixels_left -= 2;
            }
            if (y + 1) & 3 == 0 {
                mb_change_bits += self.mb_change_bits_row_size;
            }
        }
    }

    fn decode(&mut self, buf: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        self.decode_header(buf)?;
        let mut cur = self.canvas.clone();
        let algorithm = COMPRESSION_TYPES[self.compression as usize].algorithm;
        if algorithm == ALGO_RGB24H {
            self.decode_24bit(&mut cur, buf);
        } else if algorithm != ALGO_NOP {
            self.decode_16bit(&mut cur, buf);
        }
        self.canvas = cur.clone();

        let mut frame = AVFrame::new();
        frame.width = self.width;
        frame.height = self.height;
        frame.format = self.pix_fmt;
        frame.linesize[0] = self.stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&cur));
        Ok(frame)
    }
}

impl Decoder for TrueMotion1Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        if par.width <= 0 || par.height <= 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.pix_fmt = par.format;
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
                let frame = self.decode(pkt.data())?;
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
        AV_CODEC_ID_TRUEMOTION1
    }

    fn name(&self) -> &'static str {
        "truemotion1"
    }
}
// ============================================================================
// Data tables from libavcodec/truemotion1data.h
// ============================================================================

pub const YDT1: [i16; 8] = [0, -2, 2, -6, 6, -12, 12, -12];

pub const YDT2: [i16; 8] = [0, -2, 4, -6, 8, -12, 12, -12];

pub const YDT3: [i16; 8] = [4, -6, 20, -20, 46, -46, 94, -94];

pub const FAT_YDT3: [i16; 8] = [0, -15, 50, -50, 115, -115, 235, -235];

pub const YDT4: [i16; 8] = [0, -4, 4, -16, 16, -36, 36, -80];

pub const FAT_YDT4: [i16; 8] = [0, 40, 80, -76, 160, -154, 236, -236];

pub const CDT1: [i16; 8] = [0, -1, 1, -2, 3, -4, 5, -4];

pub const CDT2: [i16; 8] = [0, -4, 3, -16, 20, -32, 36, -32];

pub const FAT_CDT2: [i16; 8] = [0, -20, 15, -80, 100, -160, 180, -160];

pub const CDT3: [i16; 8] = [0, -2, 2, -8, 8, -18, 18, -40];

pub const PC_TBL2: &[u8] = &[
0x8,0x00,0x00,0x00,0x00,
0x8,0x00,0x00,0x00,0x00,
0x8,0x10,0x00,0x00,0x00,
0x8,0x01,0x00,0x00,0x00,
0x8,0x00,0x10,0x00,0x00,
0x8,0x00,0x01,0x00,0x00,
0x8,0x00,0x00,0x10,0x00,
0x8,0x00,0x00,0x01,0x00,
0x8,0x00,0x00,0x00,0x10,
0x8,0x00,0x00,0x00,0x01,
0x6,0x00,0x00,0x00,
0x6,0x10,0x00,0x00,
0x6,0x01,0x00,0x00,
0x6,0x00,0x10,0x00,
0x6,0x00,0x01,0x00,
0x6,0x00,0x00,0x01,
0x6,0x00,0x00,0x10,
0x6,0x00,0x00,0x02,
0x6,0x00,0x00,0x20,
0x6,0x20,0x10,0x00,
0x6,0x00,0x02,0x01,
0x6,0x00,0x20,0x10,
0x6,0x02,0x01,0x00,
0x6,0x11,0x00,0x00,
0x6,0x00,0x20,0x00,
0x6,0x00,0x02,0x00,
0x6,0x20,0x00,0x00,
0x6,0x01,0x10,0x00,
0x6,0x02,0x00,0x00,
0x6,0x01,0x00,0x02,
0x6,0x10,0x00,0x20,
0x6,0x00,0x01,0x02,
0x6,0x10,0x01,0x00,
0x6,0x00,0x10,0x20,
0x6,0x10,0x10,0x00,
0x6,0x10,0x00,0x01,
0x6,0x20,0x00,0x10,
0x6,0x02,0x00,0x01,
0x6,0x01,0x01,0x00,
0x6,0x01,0x00,0x10,
0x6,0x00,0x11,0x00,
0x6,0x10,0x00,0x02,
0x6,0x00,0x01,0x10,
0x6,0x00,0x00,0x11,
0x6,0x10,0x00,0x10,
0x6,0x01,0x00,0x01,
0x6,0x00,0x00,0x22,
0x6,0x02,0x01,0x01,
0x6,0x10,0x20,0x10,
0x6,0x01,0x02,0x01,
0x6,0x20,0x10,0x10,
0x6,0x01,0x00,0x20,
0x6,0x00,0x10,0x01,
0x6,0x21,0x10,0x00,
0x6,0x10,0x02,0x01,
0x6,0x12,0x01,0x00,
0x6,0x01,0x20,0x10,
0x6,0x01,0x02,0x00,
0x6,0x10,0x20,0x00,
0x6,0x00,0x10,0x02,
0x6,0x00,0x01,0x20,
0x6,0x00,0x02,0x21,
0x6,0x00,0x02,0x20,
0x6,0x00,0x00,0x12,
0x6,0x00,0x00,0x21,
0x6,0x20,0x11,0x00,
0x6,0x00,0x01,0x01,
0x6,0x11,0x10,0x00,
0x6,0x00,0x20,0x12,
0x6,0x00,0x20,0x11,
0x6,0x20,0x10,0x02,
0x6,0x02,0x01,0x20,
0x6,0x00,0x22,0x11,
0x6,0x00,0x10,0x10,
0x6,0x02,0x11,0x00,
0x6,0x00,0x21,0x10,
0x6,0x00,0x02,0x03,
0x6,0x20,0x10,0x01,
0x6,0x00,0x12,0x01,
0x4,0x11,0x00,
0x4,0x00,0x22,
0x4,0x20,0x00,
0x4,0x01,0x10,
0x4,0x02,0x20,
0x4,0x00,0x20,
0x4,0x02,0x00,
0x4,0x10,0x01,
0x4,0x00,0x11,
0x4,0x02,0x01,
0x4,0x02,0x21,
0x4,0x00,0x02,
0x4,0x20,0x02,
0x4,0x01,0x01,
0x4,0x10,0x10,
0x4,0x10,0x02,
0x4,0x22,0x00,
0x4,0x10,0x00,
0x4,0x01,0x00,
0x4,0x21,0x00,
0x4,0x12,0x00,
0x4,0x00,0x10,
0x4,0x20,0x12,
0x4,0x01,0x11,
0x4,0x00,0x01,
0x4,0x01,0x02,
0x4,0x11,0x02,
0x4,0x11,0x01,
0x4,0x10,0x20,
0x4,0x20,0x01,
0x4,0x22,0x11,
0x4,0x00,0x12,
0x4,0x20,0x10,
0x4,0x22,0x01,
0x4,0x01,0x20,
0x4,0x00,0x21,
0x4,0x10,0x11,
0x4,0x21,0x10,
0x4,0x10,0x22,
0x4,0x02,0x03,
0x4,0x12,0x01,
0x4,0x20,0x11,
0x4,0x11,0x10,
0x4,0x20,0x30,
0x4,0x11,0x20,
0x4,0x02,0x10,
0x4,0x22,0x10,
0x4,0x11,0x11,
0x4,0x30,0x20,
0x4,0x30,0x00,
0x4,0x01,0x22,
0x4,0x01,0x12,
0x4,0x02,0x11,
0x4,0x03,0x02,
0x4,0x03,0x00,
0x4,0x10,0x21,
0x4,0x12,0x20,
0x4,0x00,0x00,
0x4,0x12,0x21,
0x4,0x21,0x11,
0x4,0x02,0x22,
0x4,0x10,0x12,
0x4,0x31,0x00,
0x4,0x20,0x20,
0x4,0x00,0x03,
0x4,0x02,0x02,
0x4,0x22,0x20,
0x4,0x01,0x21,
0x4,0x21,0x02,
0x4,0x21,0x12,
0x4,0x11,0x22,
0x4,0x00,0x30,
0x4,0x12,0x11,
0x4,0x20,0x22,
0x4,0x31,0x20,
0x4,0x21,0x30,
0x4,0x22,0x02,
0x4,0x22,0x22,
0x4,0x20,0x31,
0x4,0x13,0x02,
0x4,0x03,0x10,
0x4,0x11,0x12,
0x4,0x00,0x13,
0x4,0x21,0x01,
0x4,0x12,0x03,
0x4,0x13,0x00,
0x4,0x13,0x10,
0x4,0x02,0x13,
0x4,0x30,0x01,
0x4,0x12,0x10,
0x4,0x22,0x13,
0x4,0x03,0x12,
0x4,0x31,0x01,
0x4,0x30,0x22,
0x4,0x00,0x31,
0x4,0x01,0x31,
0x4,0x02,0x23,
0x4,0x01,0x30,
0x4,0x11,0x21,
0x4,0x22,0x21,
0x4,0x01,0x13,
0x4,0x10,0x03,
0x4,0x22,0x03,
0x4,0x30,0x21,
0x4,0x21,0x31,
0x4,0x33,0x00,
0x4,0x13,0x12,
0x4,0x11,0x31,
0x4,0x30,0x02,
0x4,0x12,0x02,
0x4,0x11,0x13,
0x4,0x12,0x22,
0x4,0x20,0x32,
0x4,0x10,0x13,
0x4,0x22,0x31,
0x4,0x21,0x20,
0x4,0x01,0x33,
0x4,0x33,0x10,
0x4,0x20,0x13,
0x4,0x31,0x22,
0x4,0x13,0x30,
0x4,0x01,0x03,
0x4,0x11,0x33,
0x4,0x20,0x21,
0x4,0x13,0x31,
0x4,0x03,0x22,
0x4,0x31,0x02,
0x4,0x00,0x24,
0x2,0x00,
0x2,0x10,
0x2,0x20,
0x2,0x30,
0x2,0x40,
0x2,0x50,
0x2,0x60,
0x2,0x01,
0x2,0x11,
0x2,0x21,
0x2,0x31,
0x2,0x41,
0x2,0x51,
0x2,0x61,
0x2,0x02,
0x2,0x12,
0x2,0x22,
0x2,0x32,
0x2,0x42,
0x2,0x52,
0x2,0x62,
0x2,0x03,
0x2,0x13,
0x2,0x23,
0x2,0x33,
0x2,0x43,
0x2,0x53,
0x2,0x63,
0x2,0x04,
0x2,0x14,
0x2,0x24,
0x2,0x34,
0x2,0x44,
0x2,0x54,
0x2,0x64,
0x2,0x05,
0x2,0x15,
0x2,0x25,
0x2,0x35,
0x2,0x45,
0x2,0x55,
0x2,0x65,
0x2,0x06,
0x2,0x16,
0x2,0x26,
0x2,0x36,
0x2,0x46,
0x2,0x56,
0x2,0x66
];

pub const PC_TBL3: &[u8] = &[
0x6,0x00,0x00,0x00,
0x6,0x00,0x00,0x00,
0x6,0x00,0x00,0x01,
0x6,0x00,0x00,0x10,
0x6,0x00,0x00,0x11,
0x6,0x00,0x01,0x00,
0x6,0x00,0x01,0x01,
0x6,0x00,0x01,0x10,
0x6,0x00,0x01,0x11,
0x6,0x00,0x10,0x00,
0x6,0x00,0x10,0x01,
0x6,0x00,0x10,0x10,
0x6,0x00,0x10,0x11,
0x6,0x00,0x11,0x00,
0x6,0x00,0x11,0x01,
0x6,0x00,0x11,0x10,
0x6,0x00,0x11,0x11,
0x6,0x01,0x00,0x00,
0x6,0x01,0x00,0x01,
0x6,0x01,0x00,0x10,
0x6,0x01,0x00,0x11,
0x6,0x01,0x01,0x00,
0x6,0x01,0x01,0x01,
0x6,0x01,0x01,0x10,
0x6,0x01,0x01,0x11,
0x6,0x01,0x10,0x00,
0x6,0x01,0x10,0x01,
0x6,0x01,0x10,0x10,
0x6,0x01,0x10,0x11,
0x6,0x01,0x11,0x00,
0x6,0x01,0x11,0x01,
0x6,0x01,0x11,0x10,
0x6,0x01,0x11,0x11,
0x6,0x10,0x00,0x00,
0x6,0x10,0x00,0x01,
0x6,0x10,0x00,0x10,
0x6,0x10,0x00,0x11,
0x6,0x10,0x01,0x00,
0x6,0x10,0x01,0x01,
0x6,0x10,0x01,0x10,
0x6,0x10,0x01,0x11,
0x6,0x10,0x10,0x00,
0x6,0x10,0x10,0x01,
0x6,0x10,0x10,0x10,
0x6,0x10,0x10,0x11,
0x6,0x10,0x11,0x00,
0x6,0x10,0x11,0x01,
0x6,0x10,0x11,0x10,
0x6,0x10,0x11,0x11,
0x6,0x11,0x00,0x00,
0x6,0x11,0x00,0x01,
0x6,0x11,0x00,0x10,
0x6,0x11,0x00,0x11,
0x6,0x11,0x01,0x00,
0x6,0x11,0x01,0x01,
0x6,0x11,0x01,0x10,
0x6,0x11,0x01,0x11,
0x6,0x11,0x10,0x00,
0x6,0x11,0x10,0x01,
0x6,0x11,0x10,0x10,
0x6,0x11,0x10,0x11,
0x6,0x11,0x11,0x00,
0x6,0x11,0x11,0x01,
0x6,0x11,0x11,0x10,
0x4,0x00,0x00,
0x4,0x00,0x01,
0x4,0x00,0x02,
0x4,0x00,0x03,
0x4,0x00,0x10,
0x4,0x00,0x11,
0x4,0x00,0x12,
0x4,0x00,0x13,
0x4,0x00,0x20,
0x4,0x00,0x21,
0x4,0x00,0x22,
0x4,0x00,0x23,
0x4,0x00,0x30,
0x4,0x00,0x31,
0x4,0x00,0x32,
0x4,0x00,0x33,
0x4,0x01,0x00,
0x4,0x01,0x01,
0x4,0x01,0x02,
0x4,0x01,0x03,
0x4,0x01,0x10,
0x4,0x01,0x11,
0x4,0x01,0x12,
0x4,0x01,0x13,
0x4,0x01,0x20,
0x4,0x01,0x21,
0x4,0x01,0x22,
0x4,0x01,0x23,
0x4,0x01,0x30,
0x4,0x01,0x31,
0x4,0x01,0x32,
0x4,0x01,0x33,
0x4,0x02,0x00,
0x4,0x02,0x01,
0x4,0x02,0x02,
0x4,0x02,0x03,
0x4,0x02,0x10,
0x4,0x02,0x11,
0x4,0x02,0x12,
0x4,0x02,0x13,
0x4,0x02,0x20,
0x4,0x02,0x21,
0x4,0x02,0x22,
0x4,0x02,0x23,
0x4,0x02,0x30,
0x4,0x02,0x31,
0x4,0x02,0x32,
0x4,0x02,0x33,
0x4,0x03,0x00,
0x4,0x03,0x01,
0x4,0x03,0x02,
0x4,0x03,0x03,
0x4,0x03,0x10,
0x4,0x03,0x11,
0x4,0x03,0x12,
0x4,0x03,0x13,
0x4,0x03,0x20,
0x4,0x03,0x21,
0x4,0x03,0x22,
0x4,0x03,0x23,
0x4,0x03,0x30,
0x4,0x03,0x31,
0x4,0x03,0x32,
0x4,0x03,0x33,
0x4,0x10,0x00,
0x4,0x10,0x01,
0x4,0x10,0x02,
0x4,0x10,0x03,
0x4,0x10,0x10,
0x4,0x10,0x11,
0x4,0x10,0x12,
0x4,0x10,0x13,
0x4,0x10,0x20,
0x4,0x10,0x21,
0x4,0x10,0x22,
0x4,0x10,0x23,
0x4,0x10,0x30,
0x4,0x10,0x31,
0x4,0x10,0x32,
0x4,0x10,0x33,
0x4,0x11,0x00,
0x4,0x11,0x01,
0x4,0x11,0x02,
0x4,0x11,0x03,
0x4,0x11,0x10,
0x4,0x11,0x11,
0x4,0x11,0x12,
0x4,0x11,0x13,
0x4,0x11,0x20,
0x4,0x11,0x21,
0x4,0x11,0x22,
0x4,0x11,0x23,
0x4,0x11,0x30,
0x4,0x11,0x31,
0x4,0x11,0x32,
0x4,0x11,0x33,
0x4,0x12,0x00,
0x4,0x12,0x01,
0x4,0x12,0x02,
0x4,0x12,0x03,
0x4,0x12,0x10,
0x4,0x12,0x11,
0x4,0x12,0x12,
0x4,0x12,0x13,
0x4,0x12,0x20,
0x4,0x12,0x21,
0x4,0x12,0x22,
0x4,0x12,0x23,
0x4,0x12,0x30,
0x4,0x12,0x31,
0x4,0x12,0x32,
0x4,0x12,0x33,
0x4,0x13,0x00,
0x4,0x13,0x01,
0x4,0x13,0x02,
0x4,0x13,0x03,
0x4,0x13,0x10,
0x4,0x13,0x11,
0x4,0x13,0x12,
0x4,0x13,0x13,
0x4,0x13,0x20,
0x4,0x13,0x21,
0x4,0x13,0x22,
0x4,0x13,0x23,
0x4,0x13,0x30,
0x4,0x13,0x31,
0x4,0x13,0x32,
0x4,0x13,0x33,
0x2,0x00,
0x2,0x10,
0x2,0x20,
0x2,0x30,
0x2,0x40,
0x2,0x50,
0x2,0x60,
0x2,0x70,
0x2,0x01,
0x2,0x11,
0x2,0x21,
0x2,0x31,
0x2,0x41,
0x2,0x51,
0x2,0x61,
0x2,0x71,
0x2,0x02,
0x2,0x12,
0x2,0x22,
0x2,0x32,
0x2,0x42,
0x2,0x52,
0x2,0x62,
0x2,0x72,
0x2,0x03,
0x2,0x13,
0x2,0x23,
0x2,0x33,
0x2,0x43,
0x2,0x53,
0x2,0x63,
0x2,0x73,
0x2,0x04,
0x2,0x14,
0x2,0x24,
0x2,0x34,
0x2,0x44,
0x2,0x54,
0x2,0x64,
0x2,0x74,
0x2,0x05,
0x2,0x15,
0x2,0x25,
0x2,0x35,
0x2,0x45,
0x2,0x55,
0x2,0x65,
0x2,0x75,
0x2,0x06,
0x2,0x16,
0x2,0x26,
0x2,0x36,
0x2,0x46,
0x2,0x56,
0x2,0x66,
0x2,0x76,
0x2,0x07,
0x2,0x17,
0x2,0x27,
0x2,0x37,
0x2,0x47,
0x2,0x57,
0x2,0x67,
0x2,0x77
];

pub const PC_TBL4: &[u8] = &[
0x8,0x00,0x00,0x00,0x00,
0x8,0x00,0x00,0x00,0x00,
0x8,0x20,0x00,0x00,0x00,
0x8,0x00,0x00,0x00,0x01,
0x8,0x10,0x00,0x00,0x00,
0x8,0x00,0x00,0x00,0x02,
0x8,0x01,0x00,0x00,0x00,
0x8,0x00,0x00,0x00,0x10,
0x8,0x02,0x00,0x00,0x00,
0x6,0x00,0x00,0x00,
0x6,0x20,0x00,0x00,
0x6,0x00,0x00,0x01,
0x6,0x10,0x00,0x00,
0x6,0x00,0x00,0x02,
0x6,0x00,0x10,0x00,
0x6,0x00,0x20,0x00,
0x6,0x00,0x02,0x00,
0x6,0x00,0x01,0x00,
0x6,0x01,0x00,0x00,
0x6,0x00,0x00,0x20,
0x6,0x02,0x00,0x00,
0x6,0x00,0x00,0x10,
0x6,0x10,0x00,0x20,
0x6,0x01,0x00,0x02,
0x6,0x20,0x00,0x10,
0x6,0x02,0x00,0x01,
0x6,0x20,0x10,0x00,
0x6,0x00,0x12,0x00,
0x6,0x00,0x02,0x01,
0x6,0x02,0x01,0x00,
0x6,0x00,0x21,0x00,
0x6,0x00,0x01,0x02,
0x6,0x00,0x20,0x10,
0x6,0x00,0x00,0x21,
0x6,0x00,0x00,0x12,
0x6,0x00,0x01,0x20,
0x6,0x12,0x00,0x00,
0x6,0x00,0x10,0x20,
0x6,0x01,0x20,0x00,
0x6,0x02,0x10,0x00,
0x6,0x10,0x20,0x00,
0x6,0x01,0x02,0x00,
0x6,0x21,0x00,0x00,
0x6,0x00,0x02,0x10,
0x6,0x20,0x01,0x00,
0x6,0x00,0x22,0x00,
0x6,0x10,0x02,0x00,
0x6,0x00,0x10,0x02,
0x6,0x11,0x00,0x00,
0x6,0x00,0x11,0x00,
0x6,0x22,0x00,0x00,
0x6,0x20,0x00,0x02,
0x6,0x10,0x00,0x01,
0x6,0x00,0x20,0x01,
0x6,0x02,0x20,0x00,
0x6,0x01,0x10,0x00,
0x6,0x01,0x00,0x20,
0x6,0x00,0x20,0x02,
0x6,0x01,0x20,0x02,
0x6,0x10,0x01,0x00,
0x6,0x02,0x00,0x10,
0x6,0x00,0x10,0x01,
0x6,0x10,0x01,0x20,
0x6,0x20,0x02,0x10,
0x6,0x00,0x00,0x22,
0x6,0x10,0x00,0x02,
0x6,0x00,0x02,0x20,
0x6,0x20,0x02,0x00,
0x6,0x00,0x00,0x11,
0x6,0x02,0x10,0x01,
0x6,0x00,0x01,0x10,
0x6,0x00,0x02,0x11,
0x4,0x01,0x02,
0x4,0x02,0x01,
0x4,0x01,0x00,
0x4,0x10,0x20,
0x4,0x20,0x10,
0x4,0x20,0x00,
0x4,0x11,0x00,
0x4,0x02,0x00,
0x4,0x12,0x00,
0x4,0x00,0x21,
0x4,0x22,0x00,
0x4,0x00,0x12,
0x4,0x21,0x00,
0x4,0x02,0x11,
0x4,0x00,0x01,
0x4,0x10,0x02,
0x4,0x02,0x20,
0x4,0x20,0x11,
0x4,0x01,0x10,
0x4,0x21,0x10,
0x4,0x10,0x00,
0x4,0x10,0x22,
0x4,0x20,0x20,
0x4,0x00,0x22,
0x4,0x01,0x22,
0x4,0x20,0x01,
0x4,0x02,0x02,
0x4,0x00,0x20,
0x4,0x00,0x10,
0x4,0x00,0x11,
0x4,0x22,0x01,
0x4,0x11,0x20,
0x4,0x12,0x01,
0x4,0x12,0x20,
0x4,0x11,0x02,
0x4,0x10,0x10,
0x4,0x01,0x01,
0x4,0x02,0x21,
0x4,0x20,0x12,
0x4,0x01,0x12,
0x4,0x22,0x11,
0x4,0x21,0x12,
0x4,0x22,0x10,
0x4,0x21,0x02,
0x4,0x20,0x02,
0x4,0x10,0x01,
0x4,0x00,0x02,
0x4,0x10,0x21,
0x4,0x01,0x20,
0x4,0x11,0x22,
0x4,0x12,0x21,
0x4,0x22,0x20,
0x4,0x02,0x10,
0x4,0x02,0x22,
0x4,0x11,0x10,
0x4,0x22,0x02,
0x4,0x20,0x21,
0x4,0x01,0x11,
0x4,0x11,0x01,
0x4,0x10,0x12,
0x4,0x02,0x12,
0x4,0x20,0x22,
0x4,0x21,0x20,
0x4,0x01,0x21,
0x4,0x12,0x02,
0x4,0x21,0x11,
0x4,0x12,0x22,
0x4,0x12,0x10,
0x4,0x22,0x21,
0x4,0x10,0x11,
0x4,0x21,0x01,
0x4,0x11,0x12,
0x4,0x12,0x11,
0x4,0x66,0x66,
0x4,0x22,0x22,
0x4,0x11,0x21,
0x4,0x11,0x11,
0x4,0x21,0x22,
0x4,0x00,0x00,
0x4,0x22,0x12,
0x4,0x12,0x12,
0x4,0x21,0x21,
0x4,0x42,0x00,
0x4,0x00,0x04,
0x4,0x40,0x00,
0x4,0x30,0x00,
0x4,0x31,0x00,
0x4,0x00,0x03,
0x4,0x00,0x14,
0x4,0x00,0x13,
0x4,0x01,0x24,
0x4,0x20,0x13,
0x4,0x01,0x42,
0x4,0x14,0x20,
0x4,0x42,0x02,
0x4,0x13,0x00,
0x4,0x00,0x24,
0x4,0x31,0x20,
0x4,0x22,0x13,
0x4,0x11,0x24,
0x4,0x12,0x66,
0x4,0x30,0x01,
0x4,0x02,0x13,
0x4,0x12,0x42,
0x4,0x40,0x10,
0x4,0x40,0x02,
0x4,0x01,0x04,
0x4,0x24,0x00,
0x4,0x42,0x10,
0x4,0x21,0x13,
0x4,0x13,0x12,
0x4,0x31,0x21,
0x4,0x21,0x24,
0x4,0x00,0x40,
0x4,0x10,0x24,
0x4,0x10,0x42,
0x4,0x32,0x01,
0x4,0x11,0x42,
0x4,0x20,0x31,
0x4,0x12,0x40,
0x2,0x00,
0x2,0x10,
0x2,0x20,
0x2,0x30,
0x2,0x40,
0x2,0x50,
0x2,0x60,
0x2,0x70,
0x2,0x01,
0x2,0x11,
0x2,0x21,
0x2,0x31,
0x2,0x41,
0x2,0x51,
0x2,0x61,
0x2,0x71,
0x2,0x02,
0x2,0x12,
0x2,0x22,
0x2,0x32,
0x2,0x42,
0x2,0x52,
0x2,0x62,
0x2,0x72,
0x2,0x03,
0x2,0x13,
0x2,0x23,
0x2,0x33,
0x2,0x43,
0x2,0x53,
0x2,0x63,
0x2,0x73,
0x2,0x04,
0x2,0x14,
0x2,0x24,
0x2,0x34,
0x2,0x44,
0x2,0x54,
0x2,0x64,
0x2,0x74,
0x2,0x05,
0x2,0x15,
0x2,0x25,
0x2,0x35,
0x2,0x45,
0x2,0x55,
0x2,0x65,
0x2,0x75,
0x2,0x06,
0x2,0x16,
0x2,0x26,
0x2,0x36,
0x2,0x46,
0x2,0x56,
0x2,0x66,
0x2,0x76,
0x2,0x07,
0x2,0x17,
0x2,0x27,
0x2,0x37,
0x2,0x47,
0x2,0x57,
0x2,0x67,
0x2,0x77
];
