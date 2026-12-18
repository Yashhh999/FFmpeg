//! Infinity IMM4 decoder - literal port of `libavcodec/imm4.c` (release/9.1).
//!
//! The packet is a 32-bit byte-swapped bitstream: every 4-byte group of the
//! original packet is reversed before the big-endian bit reader consumes it.
//! After a 24-byte skip the stream carries a 32-bit frame type, 16-bit `hi`
//! and 16-bit `lo` quantiser selectors, then VLC-coded macroblocks
//! (16x16 luma + 8x8 chroma) with a simple-IDCT reconstruction. Intra
//! frames refresh the reference frame; inter frames copy/accumulate on the
//! last intra frame (upstream only replaces `prev_frame` for key frames).
//!
//! The four VLC tables are rebuilt from the exact upstream length/symbol
//! tables through [`ff_vlc_init_from_lengths`] / [`ff_vlc_init_sparse`].

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_bitstream::vlc::{ff_vlc_init_from_lengths, ff_vlc_init_sparse, VlcTable};
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_IMM4;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{AVERROR_EAGAIN, Decoder};
use rustmpeg_codecs_video::idct::{idct_add, idct_put};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{
    AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVERROR_PATCHWELCOME, AVFrame, AVPacket,
};
use std::collections::VecDeque;

const CBPLO_VLC_BITS: i32 = 6;
const CBPHI_VLC_BITS: i32 = 6;
const BLKTYPE_VLC_BITS: i32 = 9;
const BLOCK_VLC_BITS: i32 = 12;

const INTRA_CB: [u8; 3] = [24, 18, 12];
const INTER_CB: [u8; 3] = [30, 20, 15];

/// `{ symbol, length }` pairs (`cbplo`, `blktype`).
const CBPLO: [[i32; 2]; 9] = [
    [0, -6],
    [0x01, 6],
    [0x02, 6],
    [0x03, 6],
    [0x00, 4],
    [0x01, 3],
    [0x02, 3],
    [0x03, 3],
    [0x00, 1],
];

const CBPHI_BITS: [u8; 16] = [4, 5, 5, 4, 5, 4, 6, 4, 5, 6, 4, 4, 4, 4, 4, 2];
const CBPHI_CODES: [u32; 16] = [
    3, 5, 4, 9, 3, 7, 2, 11, 2, 3, 5, 10, 4, 8, 6, 3,
];

const BLKTYPE: [[i32; 2]; 21] = [
    [0, -8],
    [0x34, 9],
    [0, -9],
    [0x14, 9],
    [0, -9],
    [0x23, 8],
    [0x13, 8],
    [0x32, 8],
    [0x33, 7],
    [0x22, 7],
    [0x12, 7],
    [0x21, 7],
    [0x11, 7],
    [0x04, 6],
    [0x30, 6],
    [0x03, 5],
    [0x20, 4],
    [0x10, 4],
    [0x02, 3],
    [0x01, 3],
    [0x00, 1],
];

const BLOCK_SYMBOLS: [u16; 104] = [
    0, 0x4082, 0x4003, 0x000B, 0x000A, 0x4E01, 0x4D81, 0x4D01, 0x4C81, 0x0482, 0x0402, 0x0382,
    0x0302, 0x0282, 0x0183, 0x0103, 0x0084, 0x000C, 0x0085, 0x0B81, 0x0C01, 0x4E81, 0x4F01,
    0x4F81, 0x5001, 0x0086, 0x0104, 0x0203, 0x0283, 0x0303, 0x0502, 0x0C81, 0x0D01, 0x5081,
    0x5101, 0x5181, 0x5201, 0x5281, 0x5301, 0x5381, 0x5401, 0x0000, 0x0009, 0x0008, 0x4C01,
    0x4B81, 0x4B01, 0x4A81, 0x4A01, 0x4981, 0x4901, 0x4881, 0x4002, 0x0B01, 0x0A81, 0x0A01,
    0x0981, 0x0901, 0x0881, 0x0801, 0x0781, 0x0202, 0x0182, 0x0007, 0x0006, 0x4801, 0x4781,
    0x4701, 0x4681, 0x4601, 0x4581, 0x4501, 0x4481, 0x0701, 0x0681, 0x0102, 0x0083, 0x0005,
    0x4401, 0x4381, 0x4301, 0x4281, 0x0601, 0x0581, 0x0501, 0x0004, 0x4201, 0x4181, 0x4101,
    0x4081, 0x0481, 0x0401, 0x0381, 0x0301, 0x0082, 0x0003, 0x0281, 0x0201, 0x0181, 0x4001,
    0x0001, 0x0081, 0x0101, 0x0002,
];

const BLOCK_BITS: [i8; 104] = [
    -9, 11, 11, 11, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11,
    11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 7, 10, 10, 9,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 4, 2, 3, 4,
    4,
];

/// VLC tables built once from the upstream tables.
struct Imm4Vlc {
    cbplo: VlcTable,
    cbphi: VlcTable,
    blktype: VlcTable,
    block: VlcTable,
}

fn build_cbplo() -> Result<VlcTable, i32> {
    let lens: Vec<i8> = CBPLO.iter().map(|e| e[1] as i8).collect();
    let syms: Vec<i32> = CBPLO.iter().map(|e| e[0]).collect();
    ff_vlc_init_from_lengths(CBPLO_VLC_BITS, &lens, Some(&syms), 0)
}

fn build_blktype() -> Result<VlcTable, i32> {
    let lens: Vec<i8> = BLKTYPE.iter().map(|e| e[1] as i8).collect();
    let syms: Vec<i32> = BLKTYPE.iter().map(|e| e[0]).collect();
    ff_vlc_init_from_lengths(BLKTYPE_VLC_BITS, &lens, Some(&syms), 0)
}

fn build_vlc() -> Result<Imm4Vlc, i32> {
    let block_syms: Vec<i32> = BLOCK_SYMBOLS.iter().map(|&s| i32::from(s)).collect();
    Ok(Imm4Vlc {
        cbplo: build_cbplo()?,
        cbphi: ff_vlc_init_sparse(CBPHI_VLC_BITS, &CBPHI_BITS, &CBPHI_CODES, None)?,
        blktype: build_blktype()?,
        block: ff_vlc_init_from_lengths(
            BLOCK_VLC_BITS,
            &BLOCK_BITS,
            Some(&block_syms),
            0,
        )?,
    })
}

/// `av_frame_get_buffer` alignment (32 bytes).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

/// Persistent YUV420P frame with 32-byte aligned rows.
struct Frame420 {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    ls_y: usize,
    ls_u: usize,
}

impl Frame420 {
    fn new(width: usize, height: usize) -> Self {
        let cw = (width + 1) / 2;
        let ch = (height + 1) / 2;
        let ls_y = align32(width);
        let ls_u = align32(cw);
        // 16x16 macroblocks may write up to 15 rows past `height`; keep
        // enough rows so the IDCT never targets out-of-range memory.
        let rows_y = height.max(16).div_ceil(16) * 16;
        let rows_c = ch.max(8).div_ceil(8) * 8;
        Self {
            y: vec![0u8; ls_y * rows_y],
            u: vec![0u8; ls_u * rows_c],
            v: vec![0u8; ls_u * rows_c],
            ls_y,
            ls_u,
        }
    }

    fn plane(&self, p: usize) -> &[u8] {
        match p {
            0 => &self.y,
            1 => &self.u,
            _ => &self.v,
        }
    }

    fn plane_mut(&mut self, p: usize) -> &mut [u8] {
        match p {
            0 => &mut self.y,
            1 => &mut self.u,
            _ => &mut self.v,
        }
    }

    fn to_avframe(&self, width: i32, height: i32) -> AVFrame {
        let mut f = AVFrame::new();
        f.width = width;
        f.height = height;
        f.format = AV_PIX_FMT_YUV420P;
        f.linesize[0] = self.ls_y as i32;
        f.linesize[1] = self.ls_u as i32;
        f.linesize[2] = self.ls_u as i32;
        f.buf[0] = Some(AVBuffer::from_bytes(&self.y));
        f.buf[1] = Some(AVBuffer::from_bytes(&self.u));
        f.buf[2] = Some(AVBuffer::from_bytes(&self.v));
        f
    }
}

/// Copy an 8x8 block produced by `idct_put` into a plane at (x, y),
/// clipping writes to the plane. Blocks are always fully inside for the
/// visible area; the clip only protects padding at odd dimensions.
fn put_block(plane: &mut [u8], stride: usize, x: usize, y: usize, block: &[i16]) {
    let mut tmp = [0u8; 64];
    idct_put(&mut tmp, 8, block);
    for by in 0..8 {
        let Some(row) = plane.get_mut((y + by) * stride..) else {
            continue;
        };
        for bx in 0..8 {
            if let Some(p) = row.get_mut(x + bx) {
                *p = tmp[by * 8 + bx];
            }
        }
    }
}

/// `idct_add`: read the destination 8x8 (zero outside), accumulate the
/// IDCT, write back with clipping.
fn add_block(plane: &mut [u8], stride: usize, x: usize, y: usize, block: &[i16]) {
    let mut tmp = [0u8; 64];
    for by in 0..8 {
        for bx in 0..8 {
            tmp[by * 8 + bx] = plane
                .get((y + by) * stride + x + bx)
                .copied()
                .unwrap_or(0);
        }
    }
    idct_add(&mut tmp, 8, block);
    for by in 0..8 {
        let Some(row) = plane.get_mut((y + by) * stride..) else {
            continue;
        };
        for bx in 0..8 {
            if let Some(p) = row.get_mut(x + bx) {
                *p = tmp[by * 8 + bx];
            }
        }
    }
}

/// IMM4 decoder (`ff_imm4_decoder`).
pub struct Imm4Decoder {
    vlc: Option<Imm4Vlc>,
    width: i32,
    height: i32,
    hi: u32,
    lo: u32,
    factor: i32,
    prev: Option<Frame420>,
    opened: bool,
    flushed: bool,
    queue: VecDeque<AVFrame>,
}

impl Default for Imm4Decoder {
    fn default() -> Self {
        Self {
            vlc: None,
            width: 0,
            height: 0,
            hi: 0,
            lo: 0,
            factor: 0,
            prev: None,
            opened: false,
            flushed: false,
            queue: VecDeque::new(),
        }
    }
}

impl Imm4Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn get_cbphi(&self, gb: &mut GetBitContext, x: bool) -> Result<i32, i32> {
        let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let value = vlc.cbphi.get_vlc2(gb, 1);
        if value < 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        Ok(if x { value } else { 15 - value })
    }

    fn decode_block(
        &self,
        gb: &mut GetBitContext,
        block: usize,
        factor: i32,
        flag: bool,
        offset: i32,
        flag2: bool,
        blocks: &mut [[i16; 64]; 6],
    ) -> Result<(), i32> {
        let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        let mut i: i32 = if flag { 0 } else { 1 };
        while i < 64 {
            let value = vlc.block.get_vlc2(gb, 1);
            if value < 0 {
                return Err(AVERROR_INVALIDDATA);
            }
            let (last, len, factor2) = if value == 0 {
                let last = gb.get_bits1() != 0;
                let len = gb.get_bits(6) as i32;
                let factor2 = gb.get_sbits(8);
                (last, len, factor2)
            } else {
                let mut factor2 = value & 0x7F;
                let last = ((value >> 14) & 1) != 0;
                let len = (value >> 7) & 0x3F;
                if gb.get_bits1() != 0 {
                    factor2 = -factor2;
                }
                (last, len, factor2)
            };
            i += len;
            if i >= 64 {
                break;
            }
            let sign = if factor2 < 0 { -1 } else { 1 };
            let v = offset.wrapping_mul(sign).wrapping_add(factor.wrapping_mul(factor2));
            blocks[block][i as usize] = v as i16;
            if last {
                break;
            }
            i += 1;
        }

        if self.hi == 2 && flag2 && block < 4 {
            if flag {
                blocks[block][0] = blocks[block][0].wrapping_mul(2);
            }
            blocks[block][1] = blocks[block][1].wrapping_mul(2);
            blocks[block][8] = blocks[block][8].wrapping_mul(2);
            blocks[block][16] = blocks[block][16].wrapping_mul(2);
        }

        Ok(())
    }

    fn decode_blocks(
        &self,
        gb: &mut GetBitContext,
        cbp: u32,
        flag: bool,
        offset: i32,
        flag2: bool,
        blocks: &mut [[i16; 64]; 6],
    ) -> Result<(), i32> {
        *blocks = [[0i16; 64]; 6];
        for i in 0..6 {
            if !flag {
                let mut x = gb.get_bits(8) as i32;
                if x == 255 {
                    x = 128;
                }
                x *= 8;
                blocks[i][0] = x as i16;
            }
            if cbp & (1 << (5 - i)) != 0 {
                self.decode_block(gb, i, self.factor, flag, offset, flag2, blocks)?;
            }
        }
        Ok(())
    }

    fn decode_intra(&mut self, gb: &mut GetBitContext, frame: &mut Frame420) -> Result<(), i32> {
        let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        if self.hi == 0 {
            if self.lo > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.factor = i32::from(INTRA_CB[self.lo as usize]);
        } else {
            self.factor = self.lo as i32 * 2;
        }
        let mut offset = 0i32;
        if self.hi != 0 {
            offset = self.factor >> 1;
            if offset & 1 == 0 {
                offset -= 1;
            }
        }

        let (w, h) = (self.width.max(0) as usize, self.height.max(0) as usize);
        let mut blocks = [[0i16; 64]; 6];
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                let cbplo = vlc.cbplo.get_vlc2(gb, 1);
                if cbplo < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let flag = gb.get_bits1() != 0;
                let cbphi = self.get_cbphi(gb, true)?;
                self.decode_blocks(gb, (cbplo as u32) | ((cbphi as u32) << 2), false, offset, flag, &mut blocks)?;

                let ls_y = frame.ls_y;
                let ls_u = frame.ls_u;
                put_block(frame.plane_mut(0), ls_y, x, y, &blocks[0]);
                put_block(frame.plane_mut(0), ls_y, x + 8, y, &blocks[1]);
                put_block(frame.plane_mut(0), ls_y, x, y + 8, &blocks[2]);
                put_block(frame.plane_mut(0), ls_y, x + 8, y + 8, &blocks[3]);
                put_block(frame.plane_mut(1), ls_u, x >> 1, y >> 1, &blocks[4]);
                put_block(frame.plane_mut(2), ls_u, x >> 1, y >> 1, &blocks[5]);
                x += 16;
            }
            y += 16;
        }
        Ok(())
    }

    fn decode_inter(
        &mut self,
        gb: &mut GetBitContext,
        frame: &mut Frame420,
        prev: &Frame420,
    ) -> Result<(), i32> {
        let vlc = self.vlc.as_ref().ok_or(AVERROR_INVALIDDATA)?;
        if self.hi == 0 {
            if self.lo > 2 {
                return Err(AVERROR_INVALIDDATA);
            }
            self.factor = i32::from(INTER_CB[self.lo as usize]);
        } else {
            self.factor = self.lo as i32 * 2;
        }
        let mut offset = 0i32;
        if self.hi != 0 {
            offset = self.factor >> 1;
            if offset & 1 == 0 {
                offset -= 1;
            }
        }

        let (w, h) = (self.width.max(0) as usize, self.height.max(0) as usize);
        let mut blocks = [[0i16; 64]; 6];
        let mut y = 0usize;
        while y < h {
            let mut x = 0usize;
            while x < w {
                if gb.get_bits1() != 0 {
                    let (frame_ls_y, frame_ls_u) = (frame.ls_y, frame.ls_u);
                    copy_block(frame.plane_mut(0), frame_ls_y, prev.plane(0), prev.ls_y, x, y, 16);
                    copy_block(frame.plane_mut(1), frame_ls_u, prev.plane(1), prev.ls_u, x >> 1, y >> 1, 8);
                    copy_block(frame.plane_mut(2), frame_ls_u, prev.plane(2), prev.ls_u, x >> 1, y >> 1, 8);
                    x += 16;
                    continue;
                }

                let value = vlc.blktype.get_vlc2(gb, 1);
                if value < 0 {
                    return Err(AVERROR_INVALIDDATA);
                }
                let intra_block = value & 0x07;
                let reverse = intra_block == 3;
                let mut flag2 = false;
                if reverse {
                    flag2 = gb.get_bits1() != 0;
                }
                let cbplo = (value >> 4) as u32;
                let cbphi = self.get_cbphi(gb, reverse)?;

                if intra_block != 0 {
                    self.decode_blocks(gb, cbplo | ((cbphi as u32) << 2), false, offset, flag2, &mut blocks)?;
                    let ls_y = frame.ls_y;
                    let ls_u = frame.ls_u;
                    put_block(frame.plane_mut(0), ls_y, x, y, &blocks[0]);
                    put_block(frame.plane_mut(0), ls_y, x + 8, y, &blocks[1]);
                    put_block(frame.plane_mut(0), ls_y, x, y + 8, &blocks[2]);
                    put_block(frame.plane_mut(0), ls_y, x + 8, y + 8, &blocks[3]);
                    put_block(frame.plane_mut(1), ls_u, x >> 1, y >> 1, &blocks[4]);
                    put_block(frame.plane_mut(2), ls_u, x >> 1, y >> 1, &blocks[5]);
                } else {
                    flag2 = gb.get_bits1() != 0;
                    gb.skip_bits1();
                    self.decode_blocks(gb, cbplo | ((cbphi as u32) << 2), true, offset, flag2, &mut blocks)?;

                    let (frame_ls_y, frame_ls_u) = (frame.ls_y, frame.ls_u);
                    copy_block(frame.plane_mut(0), frame_ls_y, prev.plane(0), prev.ls_y, x, y, 16);
                    copy_block(frame.plane_mut(1), frame_ls_u, prev.plane(1), prev.ls_u, x >> 1, y >> 1, 8);
                    copy_block(frame.plane_mut(2), frame_ls_u, prev.plane(2), prev.ls_u, x >> 1, y >> 1, 8);

                    let ls_y = frame.ls_y;
                    let ls_u = frame.ls_u;
                    add_block(frame.plane_mut(0), ls_y, x, y, &blocks[0]);
                    add_block(frame.plane_mut(0), ls_y, x + 8, y, &blocks[1]);
                    add_block(frame.plane_mut(0), ls_y, x, y + 8, &blocks[2]);
                    add_block(frame.plane_mut(0), ls_y, x + 8, y + 8, &blocks[3]);
                    add_block(frame.plane_mut(1), ls_u, x >> 1, y >> 1, &blocks[4]);
                    add_block(frame.plane_mut(2), ls_u, x >> 1, y >> 1, &blocks[5]);
                }
                x += 16;
            }
            y += 16;
        }
        Ok(())
    }

    fn decode_packet(&mut self, pkt: &[u8]) -> Result<AVFrame, i32> {
        if pkt.len() <= 32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let aligned = (pkt.len() + 3) & !3;
        let mut bs = vec![0u8; aligned];
        for (i, chunk) in pkt.chunks(4).enumerate() {
            for (j, &b) in chunk.iter().rev().enumerate() {
                bs[i * 4 + j] = b;
            }
        }
        let mut gb = GetBitContext::init_get_bits(&bs);

        let mut width = self.width;
        let mut height = self.height;
        let scaled = pkt[8];
        if scaled < 2 {
            match pkt[10] {
                1 => {
                    width = 352;
                    height = 240;
                }
                2 => {
                    width = 704;
                    height = 240;
                }
                4 => {
                    width = 480;
                    height = 704;
                }
                17 => {
                    width = 352;
                    height = 288;
                }
                18 => {
                    width = 704;
                    height = 288;
                }
                _ => {
                    width = 704;
                    height = 576;
                }
            }
        }

        gb.skip_bits_long(24 * 8);
        let ty = gb.get_bits_long(32);
        self.hi = gb.get_bits(16);
        self.lo = gb.get_bits(16);

        let key = match ty {
            0x1978_1977 => true,
            0x1225_0926 => false,
            _ => return Err(AVERROR_PATCHWELCOME),
        };

        if self.width != width || self.height != height {
            if !key {
                return Err(AVERROR_INVALIDDATA);
            }
            self.prev = None;
        }
        self.width = width;
        self.height = height;

        let mb_count = ((width.max(0) as i64 + 15) / 16) * ((height.max(0) as i64 + 15) / 16);
        if mb_count > i64::from(gb.bits_left()) {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = Frame420::new(width.max(0) as usize, height.max(0) as usize);
        if key {
            self.decode_intra(&mut gb, &mut frame)?;
        } else {
            let prev = self.prev.as_ref().ok_or(AVERROR_INVALIDDATA)?;
            // Split borrow: decode into a fresh frame while reading prev.
            let prev_snapshot = Frame420 {
                y: prev.y.clone(),
                u: prev.u.clone(),
                v: prev.v.clone(),
                ls_y: prev.ls_y,
                ls_u: prev.ls_u,
            };
            self.decode_inter(&mut gb, &mut frame, &prev_snapshot)?;
        }

        let out = frame.to_avframe(width, height);
        if key {
            self.prev = Some(frame);
        }
        Ok(out)
    }
}

/// `copy_block16` / `copy_block8`: copy a square block row by row.
fn copy_block(dst: &mut [u8], dst_ls: usize, src: &[u8], src_ls: usize, x: usize, y: usize, n: usize) {
    for by in 0..n {
        let Some(drow) = dst.get_mut((y + by) * dst_ls..) else {
            continue;
        };
        let srow = src
            .get((y + by) * src_ls + x..)
            .unwrap_or(&[]);
        for bx in 0..n {
            if let (Some(d), Some(&s)) = (drow.get_mut(x + bx), srow.get(bx)) {
                *d = s;
            }
        }
    }
}

/// `av_image_check_size`: positive dimensions and
/// `(w + 128) * (h + 128) < INT_MAX / 8`.
fn image_check_size(w: i32, h: i32) -> bool {
    let (w, h) = (i64::from(w), i64::from(h));
    w > 0 && h > 0 && (w + 128) * (h + 128) < i64::from(i32::MAX / 8)
}

impl Decoder for Imm4Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        // decode_init: av_image_check_size + width/height multiple of 4.
        if !image_check_size(par.width, par.height) || (par.width & 3) != 0 || (par.height & 3) != 0 {
            return Err(AVERROR_INVALIDDATA);
        }
        self.width = par.width;
        self.height = par.height;
        self.vlc = Some(build_vlc()?);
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
                let f = self.decode_packet(pkt.data())?;
                self.queue.push_back(f);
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
        self.prev = None;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_IMM4
    }

    fn name(&self) -> &'static str {
        "imm4"
    }
}
