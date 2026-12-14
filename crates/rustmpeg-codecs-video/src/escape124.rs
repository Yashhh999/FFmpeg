//! Escape 124 decoder — port of `libavcodec/escape124.c`
//! (RGB555, codebooks + superblock macroblocks).

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_ESCAPE124;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_RGB555;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

#[derive(Debug, Clone, Default)]
struct CodeBook {
    depth: usize,
    blocks: Vec<[u16; 4]>,
}

const MASK_MATRIX: [u32; 16] = [
    0x1, 0x2, 0x10, 0x20,
    0x4, 0x8, 0x40, 0x80,
    0x100, 0x200, 0x1000, 0x2000,
    0x400, 0x800, 0x4000, 0x8000,
];

fn av_log2(v: u32) -> u32 {
    31 - v.leading_zeros()
}

/// Escape124 decoder.
#[derive(Debug)]
pub struct Escape124Decoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    num_superblocks: usize,
    codebooks: [CodeBook; 3],
    prev: Vec<u8>,
    have_prev: bool,
}

impl Default for Escape124Decoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            num_superblocks: 0,
            codebooks: [CodeBook::default(), CodeBook::default(), CodeBook::default()],
            prev: Vec::new(),
            have_prev: false,
        }
    }
}

impl Escape124Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn unpack_codebook(&self, gb: &mut GetBitContext, depth: usize, size: usize) -> CodeBook {
        let mut blocks = vec![[0u16; 4]; size];
        for i in 0..size {
            let mask_bits = gb.get_bits(4);
            let c0 = gb.get_bits(15) as u16;
            let c1 = gb.get_bits(15) as u16;
            for j in 0..4 {
                blocks[i][j] = if (mask_bits >> j) & 1 != 0 { c1 } else { c0 };
            }
        }
        CodeBook { depth, blocks }
    }

    fn decode_macroblock(&self, gb: &mut GetBitContext, cb_index: &mut usize, sb_index: usize) -> [u16; 4] {
        let value = gb.get_bits1();
        if value != 0 {
            static TRANS: [[usize; 2]; 3] = [[2, 1], [0, 2], [1, 0]];
            let v2 = gb.get_bits1() as usize;
            *cb_index = TRANS[*cb_index][v2];
        }
        let depth = self.codebooks[*cb_index].depth;
        let mut block_index = if depth == 0 { 0 } else { gb.get_bits(depth as i32) as usize };
        if *cb_index == 1 {
            block_index += sb_index << self.codebooks[1].depth;
        }
        if block_index >= self.codebooks[*cb_index].blocks.len() {
            return [0; 4];
        }
        self.codebooks[*cb_index].blocks[block_index]
    }

    fn decode_skip_count(&self, gb: &mut GetBitContext) -> i64 {
        if gb.bits_left() < 1 {
            return -1;
        }
        let mut value = gb.get_bits1() as i64;
        if value == 0 {
            return value;
        }
        value += gb.get_bits(3) as i64;
        if value != 1 + 7 {
            return value;
        }
        value += gb.get_bits(7) as i64;
        if value != 8 + 127 {
            return value;
        }
        value + gb.get_bits(12) as i64
    }

    fn insert_mb(sb: &mut [u16; 64], mb: [u16; 4], index: usize) {
        // dst = pixels32 + index + (index & -4); writes dst[0], dst[4] (u32)
        let base = index + (index & !3);
        let lo = mb[0] as u32 | ((mb[1] as u32) << 16);
        let hi = mb[2] as u32 | ((mb[3] as u32) << 16);
        let put32 = |sb: &mut [u16; 64], word_idx: usize, v: u32| {
            sb[word_idx * 2] = (v & 0xFFFF) as u16;
            sb[word_idx * 2 + 1] = (v >> 16) as u16;
        };
        put32(sb, base, lo);
        put32(sb, base + 4, hi);
    }

    fn copy_superblock(dst: &mut [u8], stride: usize, src: Option<&[u8]>, soff: usize, sstride: usize) {
        if let Some(src) = src {
            for y in 0..8 {
                dst[y * stride..y * stride + 16]
                    .copy_from_slice(&src[soff + y * sstride..soff + y * sstride + 16]);
            }
        } else {
            for y in 0..8 {
                dst[y * stride..y * stride + 16].fill(0);
            }
        }
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        let mut gb = GetBitContext::init_get_bits(data);
        let n_sb = self.num_superblocks;
        if gb.bits_left() < 64 + (n_sb as i64 * 23 / 4320) as i32 {
            return Err(AVERROR_INVALIDDATA);
        }
        let frame_flags = gb.get_bits(32);
        let _frame_size = gb.get_bits(32);
        if (frame_flags & 0x114) == 0 || (frame_flags & 0x780_0000) == 0 {
            if !self.have_prev {
                return Err(AVERROR_INVALIDDATA);
            }
            // leave last frame unchanged: emit copy of prev
            let mut frame = AVFrame::new();
            frame.format = AV_PIX_FMT_RGB555;
            frame.width = self.width;
            frame.height = self.height;
            frame.linesize[0] = (self.width as usize * 2) as i32;
            frame.buf[0] = Some(AVBuffer::from_bytes(&self.prev));
            return Ok(frame);
        }
        for i in 0..3 {
            if frame_flags & (1 << (17 + i)) != 0 {
                let (cb_depth, cb_size) = if i == 2 {
                    let sz = gb.get_bits(20) as usize;
                    if sz == 0 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    (av_log2(sz as u32 - 1) as usize + 1, sz)
                } else {
                    let d = gb.get_bits(4) as usize;
                    let sz = if i == 0 { 1usize << d } else { n_sb << d };
                    (d, sz)
                };
                if n_sb >= (i32::MAX as usize) >> cb_depth {
                    return Err(AVERROR_INVALIDDATA);
                }
                if cb_size >= i32::MAX as usize / 34 || gb.bits_left() < (cb_size * 34) as i32 {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.codebooks[i] = self.unpack_codebook(&mut gb, cb_depth, cb_size);
            }
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let mut plane = vec![0u8; w * h * 2];
        let per_row = w / 8;
        let mut cb_index = 1usize;
        let mut skip: i64 = -1;
        let mut sb_col = 0usize;
        let mut new_off = 0usize;
        let mut old_off = 0usize;
        for sb_index in 0..n_sb {
            if skip == -1 {
                skip = self.decode_skip_count(&mut gb);
            }
            if skip > 0 {
                // copy from prev (zero if none)
                if self.have_prev {
                    let prevc = self.prev.clone();
                    Self::copy_superblock(&mut plane[new_off..], w * 2, Some(&prevc), old_off, w * 2);
                }
            } else {
                let mut sb = [0u16; 64];
                if self.have_prev {
                    let prevc = self.prev.clone();
                    // copy old superblock (8x8 u16) into sb
                    for y in 0..8 {
                        for x in 0..8 {
                            let o = old_off + y * (w * 2) + x * 2;
                            sb[y * 8 + x] = u16::from_le_bytes([prevc[o], prevc[o + 1]]);
                        }
                    }
                }
                let mut multi_mask: u32 = 0;
                while gb.bits_left() >= 1 && gb.get_bits1() == 0 {
                    let mb = self.decode_macroblock(&mut gb, &mut cb_index, sb_index);
                    let mask = gb.get_bits(16);
                    multi_mask |= mask;
                    for i in 0..16 {
                        if mask & MASK_MATRIX[i] != 0 {
                            Self::insert_mb(&mut sb, mb, i);
                        }
                    }
                }
                if gb.get_bits1() == 0 {
                    let inv_mask = gb.get_bits(4);
                    for i in 0..4 {
                        if inv_mask & (1 << i) != 0 {
                            multi_mask ^= 0xF << (i * 4);
                        } else {
                            multi_mask ^= gb.get_bits(4) << (i * 4);
                        }
                    }
                    for i in 0..16 {
                        if multi_mask & MASK_MATRIX[i] != 0 {
                            let mb = self.decode_macroblock(&mut gb, &mut cb_index, sb_index);
                            Self::insert_mb(&mut sb, mb, i);
                        }
                    }
                } else if frame_flags & (1 << 16) != 0 {
                    while gb.bits_left() >= 1 && gb.get_bits1() == 0 {
                        let mb = self.decode_macroblock(&mut gb, &mut cb_index, sb_index);
                        let idx = gb.get_bits(4) as usize;
                        Self::insert_mb(&mut sb, mb, idx);
                    }
                }
                // write sb into plane (as u16 LE rows)
                for y in 0..8 {
                    for x in 0..8 {
                        let o = new_off + y * (w * 2) + x * 2;
                        plane[o..o + 2].copy_from_slice(&sb[y * 8 + x].to_le_bytes());
                    }
                }
            }
            sb_col += 1;
            new_off += 8 * 2;
            old_off += 8 * 2;
            if sb_col == per_row {
                new_off += (w * 2) * 8 - per_row * 16;
                old_off += (w * 2) * 8 - per_row * 16;
                sb_col = 0;
            }
            skip -= 1;
        }
        self.prev = plane.clone();
        self.have_prev = true;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_RGB555;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = (w * 2) as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&plane));
        Ok(frame)
    }
}

impl Decoder for Escape124Decoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.num_superblocks = ((par.width as usize) / 8) * ((par.height as usize) / 8);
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
                let frame = self.decode_frame_inner(pkt.data())?;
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
        self.prev.clear();
        self.have_prev = false;
        self.codebooks = [CodeBook::default(), CodeBook::default(), CodeBook::default()];
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_ESCAPE124
    }

    fn name(&self) -> &'static str {
        "escape124"
    }
}
