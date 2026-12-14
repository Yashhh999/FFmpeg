//! Apple ProRes decoder — port of `libavcodec/proresdec.c` (release/9.1)
//! + `proresdsp.c` + `simple_idct_template.c` int16 10/12-bit paths.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_PRORES;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::{AV_PIX_FMT_YUV422P10LE, AV_PIX_FMT_YUV444P10LE};
// AV_PIX_FMT_YUVA422P10LE=89, YUVA444P10LE=91, YUV422P12LE=127,
// YUV444P12LE=131, YUVA422P12LE=185, YUVA444P12LE=187 (pixfmt.rs table).
use rustmpeg_util::{mktag, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

pub const PROG_SCAN: [u8; 64] = [
    0, 1, 8, 9, 2, 3, 10, 11, 16, 17, 24, 25, 18, 19, 26, 27, 4, 5, 12, 20, 13, 6, 7, 14, 21, 28,
    29, 22, 15, 23, 30, 31, 32, 33, 40, 48, 41, 34, 35, 42, 49, 56, 57, 50, 43, 36, 37, 44, 51, 58,
    59, 52, 45, 38, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
pub const INTL_SCAN: [u8; 64] = [
    0, 8, 1, 9, 16, 24, 17, 25, 2, 10, 3, 11, 18, 26, 19, 27, 32, 40, 33, 34, 41, 48, 56, 49, 42,
    35, 43, 50, 57, 58, 51, 59, 4, 12, 5, 6, 13, 20, 28, 21, 14, 7, 15, 22, 29, 36, 44, 37, 30,
    23, 31, 38, 45, 52, 60, 53, 46, 39, 47, 54, 61, 62, 55, 63,
];
const DC_CB: [u8; 7] = [0x04, 0x28, 0x28, 0x4D, 0x4D, 0x70, 0x70];
const RUN_CB: [u8; 16] = [
    0x06, 0x06, 0x05, 0x05, 0x04, 0x29, 0x29, 0x29, 0x29, 0x28, 0x28, 0x28, 0x28, 0x28, 0x28, 0x4C,
];
const LEV_CB: [u8; 10] = [0x04, 0x0A, 0x05, 0x06, 0x04, 0x28, 0x28, 0x28, 0x28, 0x4C];
const FIRST_DC_CB: u8 = 0xB8;

struct W {
    w1: i32,
    w2: i32,
    w3: i32,
    w4: i32,
    w5: i32,
    w6: i32,
    w7: i32,
    row_shift: i32,
    col_shift: u32,
    dc_shift: i32,
}
const W10: W = W { w1: 22725, w2: 21407, w3: 19265, w4: 16384, w5: 12873, w6: 8867, w7: 4520, row_shift: 13, col_shift: 18, dc_shift: 1 };
const W12: W = W { w1: 45451, w2: 42813, w3: 38531, w4: 32767, w5: 25746, w6: 17734, w7: 9041, row_shift: 16, col_shift: 17, dc_shift: -1 };

fn idct_row(row: &mut [i16; 8], w: &W, extra_shift: i32) {
    if row[1] == 0 && row[2] == 0 && row[3] == 0 && row[4] == 0 && row[5] == 0 && row[6] == 0 && row[7] == 0 {
        let d = w.dc_shift - extra_shift;
        let temp: i32 = if d >= 0 {
            (row[0] as i32 * (1 << d)) & 0xFFFF
        } else {
            ((row[0] as i32 + (1 << (-d - 1))) >> (-d)) & 0xFFFF
        };
        row.fill((temp as u16) as i16);
        return;
    }
    let mut a0 = w.w4 * row[0] as i32 + (1 << (w.row_shift + extra_shift - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += w.w2 * row[2] as i32;
    a1 += w.w6 * row[2] as i32;
    a2 -= w.w6 * row[2] as i32;
    a3 -= w.w2 * row[2] as i32;
    let mut b0 = w.w1 * row[1] as i32 + w.w3 * row[3] as i32;
    let mut b1 = w.w3 * row[1] as i32 - w.w7 * row[3] as i32;
    let mut b2 = w.w5 * row[1] as i32 - w.w1 * row[3] as i32;
    let mut b3 = w.w7 * row[1] as i32 - w.w5 * row[3] as i32;
    if row[4] != 0 || row[5] != 0 || row[6] != 0 || row[7] != 0 {
        a0 += w.w4 * row[4] as i32 + w.w6 * row[6] as i32;
        a1 += -w.w4 * row[4] as i32 - w.w2 * row[6] as i32;
        a2 += -w.w4 * row[4] as i32 + w.w2 * row[6] as i32;
        a3 += w.w4 * row[4] as i32 - w.w6 * row[6] as i32;
        b0 += w.w5 * row[5] as i32 + w.w7 * row[7] as i32;
        b1 += -w.w1 * row[5] as i32 - w.w5 * row[7] as i32;
        b2 += w.w7 * row[5] as i32 + w.w3 * row[7] as i32;
        b3 += w.w3 * row[5] as i32 - w.w1 * row[7] as i32;
    }
    let sh = (w.row_shift + extra_shift) as u32;
    row[0] = ((a0 + b0) >> sh) as i16;
    row[7] = ((a0 - b0) >> sh) as i16;
    row[1] = ((a1 + b1) >> sh) as i16;
    row[6] = ((a1 - b1) >> sh) as i16;
    row[2] = ((a2 + b2) >> sh) as i16;
    row[5] = ((a2 - b2) >> sh) as i16;
    row[3] = ((a3 + b3) >> sh) as i16;
    row[4] = ((a3 - b3) >> sh) as i16;
}

fn idct_col(block: &mut [i16; 64], c: usize, w: &W) {
    let col = |r: usize| block[r * 8 + c] as i32;
    let mut a0 = w.w4 * (col(0) + ((1i32 << (w.col_shift - 1)) / w.w4));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;
    a0 += w.w2 * col(2);
    a1 += w.w6 * col(2);
    a2 -= w.w6 * col(2);
    a3 -= w.w2 * col(2);
    let mut b0 = w.w1 * col(1) + w.w3 * col(3);
    let mut b1 = w.w3 * col(1) - w.w7 * col(3);
    let mut b2 = w.w5 * col(1) - w.w1 * col(3);
    let mut b3 = w.w7 * col(1) - w.w5 * col(3);
    if col(4) != 0 {
        a0 += w.w4 * col(4);
        a1 -= w.w4 * col(4);
        a2 -= w.w4 * col(4);
        a3 += w.w4 * col(4);
    }
    if col(5) != 0 {
        b0 += w.w5 * col(5);
        b1 -= w.w1 * col(5);
        b2 += w.w7 * col(5);
        b3 += w.w3 * col(5);
    }
    if col(6) != 0 {
        a0 += w.w6 * col(6);
        a1 -= w.w2 * col(6);
        a2 += w.w2 * col(6);
        a3 -= w.w6 * col(6);
    }
    if col(7) != 0 {
        b0 += w.w7 * col(7);
        b1 -= w.w5 * col(7);
        b2 += w.w3 * col(7);
        b3 -= w.w1 * col(7);
    }
    let s = w.col_shift;
    block[c] = ((a0 + b0) >> s) as i16;
    block[8 + c] = ((a1 + b1) >> s) as i16;
    block[16 + c] = ((a2 + b2) >> s) as i16;
    block[24 + c] = ((a3 + b3) >> s) as i16;
    block[32 + c] = ((a3 - b3) >> s) as i16;
    block[40 + c] = ((a2 - b2) >> s) as i16;
    block[48 + c] = ((a1 - b1) >> s) as i16;
    block[56 + c] = ((a0 - b0) >> s) as i16;
}

fn idct_put_prores(block: &mut [i16; 64], qmat: &[i16; 64], is12: bool, dst: &mut [u16], stride: usize) {
    let w = if is12 { &W12 } else { &W10 };
    let extra = if is12 { 0 } else { 2 };
    for i in 0..64 {
        block[i] = block[i].wrapping_mul(qmat[i]);
    }
    for r in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[r * 8..r * 8 + 8]);
        idct_row(&mut row, w, extra);
        block[r * 8..r * 8 + 8].copy_from_slice(&row);
    }
    for c in 0..8 {
        block[c] = block[c].wrapping_add(8192);
        idct_col(block, c, w);
    }
    let (lo, hi): (i32, i32) = if is12 { (4, (1 << 12) - 5) } else { (4, (1 << 10) - 5) };
    for y in 0..8 {
        for x in 0..8 {
            dst[y * stride + x] = (block[y * 8 + x] as i32).clamp(lo, hi) as u16;
        }
    }
}

fn decode_codeword(gb: &mut GetBitContext, codebook: u8) -> Result<u32, i32> {
    let buf = gb.show_bits(32);
    let switch_bits = (codebook & 3) as i32;
    let rice_order = (codebook >> 5) as i32;
    let exp_order = ((codebook >> 2) & 7) as i32;
    let q: i32 = if buf == 0 { 32 } else { buf.leading_zeros() as i32 };
    if q > switch_bits {
        let bits = exp_order - switch_bits + (q << 1);
        if bits > 31 {
            return Err(AVERROR_INVALIDDATA); //1);
        }
        let val = (buf >> (32 - bits)) as i32 - (1 << exp_order) + ((switch_bits + 1) << rice_order);
        gb.skip_bits(bits);
        Ok(val as u32)
    } else if rice_order > 0 {
        let bits = q + 1 + rice_order;
        let val = (q << rice_order) + ((buf >> (32 - bits)) as i32 & ((1 << rice_order) - 1));
        gb.skip_bits(bits);
        Ok(val as u32)
    } else {
        gb.skip_bits(q + 1);
        Ok(q as u32)
    }
}

fn to_signed(x: u32) -> i32 {
    ((x >> 1) as i32) ^ (-((x & 1) as i32))
}

fn decode_dcs(gb: &mut GetBitContext, blocks: &mut [i16]) -> Result<(), i32> {
    let n = blocks.len() / 64;
    let code = decode_codeword(gb, FIRST_DC_CB)?;
    let mut prev_dc = to_signed(code);
    blocks[0] = prev_dc as i16;
    let mut sign: i32 = 0;
    let mut code_idx = 5usize;
    for i in 1..n {
        let code = decode_codeword(gb, DC_CB[code_idx])?;
        if code != 0 {
            sign ^= -((code & 1) as i32);
        } else {
            sign = 0;
        }
        prev_dc += (((code as i32 + 1) >> 1) ^ sign) - sign;
        blocks[i * 64] = prev_dc as i16;
        code_idx = (code.min(6)) as usize;
    }
    Ok(())
}

fn decode_acs(gb: &mut GetBitContext, blocks: &mut [i16], scan: &[u8; 64]) -> Result<(), i32> {
    let bps = blocks.len() / 64;
    let log2_block_count = bps.trailing_zeros();
    let block_mask = bps - 1;
    let max_coeffs = 64usize << log2_block_count;
    let mut run: u32 = 4;
    let mut level: u32 = 2;
    let mut pos = block_mask;
    loop {
        let left_bits = gb.bits_left();
        if left_bits <= 0 || (left_bits < 32 && gb.show_bits(left_bits) == 0) {
            break;
        }
        run = decode_codeword(gb, RUN_CB[run.min(15) as usize])?;
        pos += run as usize + 1;
        if pos >= max_coeffs {
            return Err(AVERROR_INVALIDDATA); //2);
        }
        level = decode_codeword(gb, LEV_CB[level.min(9) as usize])? + 1;
        let i = pos >> log2_block_count;
        let sign = -(gb.get_bits1() as i32);
        blocks[((pos & block_mask) << 6) + scan[i] as usize] =
            (((level as i32) ^ sign) - sign).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }
    Ok(())
}

fn unpack_alpha(gb: &mut GetBitContext, dst: &mut [u16], num_bits: i32, is12: bool) {
    let mask: i32 = (1 << num_bits) - 1;
    let n = dst.len();
    let mut idx = 0usize;
    let mut alpha_val: i32 = mask;
    let shift = |v: i32| -> u16 {
        if num_bits == 16 {
            if is12 { (v >> 4) as u16 } else { (v >> 6) as u16 }
        } else if is12 {
            ((v << 4) | (v >> 4)) as u16
        } else {
            ((v << 2) | (v >> 6)) as u16
        }
    };
    loop {
        loop {
            let val: i32 = if gb.get_bits1() != 0 {
                gb.get_bits(num_bits) as i32
            } else {
                let mut v = gb.get_bits(if num_bits == 16 { 7 } else { 4 }) as i32;
                let s = v & 1;
                v = (v + 2) >> 1;
                if s != 0 { -v } else { v }
            };
            alpha_val = (alpha_val + val) & mask;
            dst[idx] = shift(alpha_val);
            idx += 1;
            if idx >= n {
                break;
            }
            if !(gb.bits_left() > 0 && gb.get_bits1() != 0) {
                break;
            }
        }
        let mut val = gb.get_bits(4) as usize;
        if val == 0 {
            val = gb.get_bits(11) as usize;
        }
        if idx + val > n {
            val = n - idx;
        }
        for _ in 0..val {
            dst[idx] = shift(alpha_val);
            idx += 1;
        }
        if idx >= n {
            break;
        }
    }
}

struct Slice {
    mb_x: usize,
    mb_y: usize,
    mb_count: usize,
    off: usize,
    size: usize,
}

fn rb16(b: &[u8], o: usize) -> usize {
    ((b[o] as usize) << 8) | b[o + 1] as usize
}
fn rb32(b: &[u8], o: usize) -> usize {
    ((b[o] as usize) << 24) | ((b[o + 1] as usize) << 16) | ((b[o + 2] as usize) << 8) | b[o + 3] as usize
}

fn decode_slice_luma(
    plane: &mut [u16],
    stride: usize,
    base: usize,
    buf: &[u8],
    mb_count: usize,
    qmat: &[i16; 64],
    is12: bool,
    scan: &[u8; 64],
) -> Result<(), i32> {
    let bps = mb_count << 2;
    let mut blocks = vec![0i16; bps * 64];
    let mut gb = GetBitContext::init_get_bits(buf);
    decode_dcs(&mut gb, &mut blocks)?;
    decode_acs(&mut gb, &mut blocks, scan)?;
    let mut block = [0i16; 64];
    for mb in 0..mb_count {
        let dst = base + mb * 16;
        let offs = [0, 8, 8 * stride, 8 * stride + 8];
        for (k, &off) in offs.iter().enumerate() {
            block.copy_from_slice(&blocks[(mb * 4 + k) * 64..(mb * 4 + k) * 64 + 64]);
            idct_put_prores(&mut block, qmat, is12, &mut plane[dst + off..], stride);
        }
    }
    Ok(())
}

fn decode_slice_chroma(
    plane: &mut [u16],
    stride: usize,
    base: usize,
    buf: &[u8],
    mb_count: usize,
    qmat: &[i16; 64],
    is12: bool,
    scan: &[u8; 64],
    log2_bpmb: u32,
) -> Result<(), i32> {
    let bps = mb_count << log2_bpmb;
    let mut blocks = vec![0i16; bps * 64];
    if !buf.is_empty() {
        let mut gb = GetBitContext::init_get_bits(buf);
        decode_dcs(&mut gb, &mut blocks)?;
        decode_acs(&mut gb, &mut blocks, scan)?;
    }
    let mut block = [0i16; 64];
    let mut idx = 0usize;
    let mut dst = base;
    for _mb in 0..mb_count {
        for _j in 0..log2_bpmb {
            for k in 0..2 {
                block.copy_from_slice(&blocks[idx * 64..idx * 64 + 64]);
                idx += 1;
                let off = if k == 0 { 0 } else { 8 * stride };
                idct_put_prores(&mut block, qmat, is12, &mut plane[dst + off..], stride);
            }
            dst += 8;
        }
    }
    Ok(())
}

fn decode_slice_alpha(
    plane: &mut [u16],
    stride: usize,
    base: usize,
    buf: &[u8],
    mb_count: usize,
    is12: bool,
) {
    let num_coeffs = mb_count * 256;
    let mut tmp = vec![0u16; num_coeffs];
    let mut gb = GetBitContext::init_get_bits(buf);
    unpack_alpha(&mut gb, &mut tmp, if is12 { 16 } else { 8 }, is12);
    for r in 0..16 {
        let src = r * mb_count * 16;
        let dst = base + r * stride;
        plane[dst..dst + mb_count * 16].copy_from_slice(&tmp[src..src + mb_count * 16]);
    }
}

#[derive(Debug)]
pub struct ProresDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    codec_tag: u32,
    bits_per_coded: i32,
}

impl Default for ProresDecoder {
    fn default() -> Self {
        Self { queue: VecDeque::new(), flushed: false, opened: false, width: 0, height: 0, codec_tag: 0, bits_per_coded: 0 }
    }
}

impl ProresDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn decode_frame_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 28 || &data[4..8] != b"icpf" {
            return Err(AVERROR_INVALIDDATA); //3);
        }
        let is12 = {
            let tag = self.codec_tag;
            tag == mktag(b'a', b'p', b'4', b'h') as u32 || tag == mktag(b'a', b'p', b'4', b'x') as u32
        } || self.bits_per_coded == 12;
        let buf_all = &data[8..];
        let frame_hdr = rb16(buf_all, 0);
        if frame_hdr > buf_all.len() {
            return Err(AVERROR_INVALIDDATA); //4);
        }
        if rb16(buf_all, 2) > 1 {
            return Err(-mktag(b'P', b'A', b'W', b'E'));
        }
        let (width, height) = (rb16(buf_all, 8) as i32, rb16(buf_all, 10) as i32);
        if width <= 0 || height <= 0 {
            return Err(AVERROR_INVALIDDATA); //5);
        }
        if frame_hdr < 21 {
            return Err(AVERROR_INVALIDDATA); //6);
        }
        let hdr_flags_byte = buf_all[12];
        let frame_type = (hdr_flags_byte >> 2) & 3;
        let alpha_info = buf_all[17] & 0xF;
        if alpha_info > 2 {
            return Err(AVERROR_INVALIDDATA); //7);
        }
        let is444 = (hdr_flags_byte & 0xC0) == 0xC0;
        let pix_fmt = if is12 {
            if alpha_info != 0 {
                if is444 { 187 } else { 185 }
            } else if is444 { 131 } else { 127 }
        } else if alpha_info != 0 {
            if is444 { 91 } else { 89 }
        } else if is444 {
            AV_PIX_FMT_YUV444P10LE
        } else {
            AV_PIX_FMT_YUV422P10LE
        };
        // quant matrices (identity permutation)
        let mut qmat_luma = [4u8; 64];
        let mut qmat_chroma = [4u8; 64];
        let flags = buf_all[19];
        let mut ptr = 20usize;
        if flags & 2 != 0 {
            if buf_all.len() - ptr < 64 {
                return Err(AVERROR_INVALIDDATA); //8);
            }
            qmat_luma.copy_from_slice(&buf_all[ptr..ptr + 64]);
            ptr += 64;
        }
        if flags & 1 != 0 {
            if buf_all.len() - ptr < 64 {
                return Err(AVERROR_INVALIDDATA); //9);
            }
            qmat_chroma.copy_from_slice(&buf_all[ptr..ptr + 64]);
        } else {
            qmat_chroma = qmat_luma;
        }
        let scan: &[u8; 64] = if frame_type == 0 { &PROG_SCAN } else { &INTL_SCAN };
        let interlaced = frame_type != 0;
        let mb_width = (((width as usize) + 15) >> 4).max(1);
        let mb_height = if interlaced {
            (((height as usize) + 31) >> 5).max(1)
        } else {
            (((height as usize) + 15) >> 4).max(1)
        };
        let luma_w = mb_width * 16;
        let luma_h = mb_height * 16 * (if interlaced { 2 } else { 1 });
        let chroma_w = if is444 { luma_w } else { mb_width * 8 };
        let chroma_h = luma_h;
        let mut planes: Vec<Vec<u16>> = vec![
            vec![0u16; luma_w * luma_h],
            vec![0u16; chroma_w * chroma_h],
            vec![0u16; chroma_w * chroma_h],
        ];
        if alpha_info != 0 {
            planes.push(vec![0u16; luma_w * luma_h]);
        }
        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = pix_fmt;
        if interlaced {
            frame.flags |= 1;
            if frame_type == 1 {
                frame.flags |= 2;
            }
        }
        self.width = width;
        self.height = height;
        let buf = &buf_all[frame_hdr..];
        let mut rest = buf;
        let mut first_field = true;
        loop {
            let pic_size = self.decode_picture(
                rest, &mut planes, (luma_w, chroma_w), frame_type, is444, is12, &qmat_luma, &qmat_chroma, scan,
                mb_width, mb_height, first_field, &frame,
            )?;
            if pic_size == 0 || pic_size > rest.len() {
                return Err(AVERROR_INVALIDDATA); //10);
            }
            rest = &rest[pic_size..];
            if interlaced && !rest.is_empty() && first_field {
                first_field = false;
                continue;
            }
            break;
        }
        for (i, pl) in planes.iter().enumerate() {
            let bytes: Vec<u8> = pl.iter().flat_map(|v| v.to_le_bytes()).collect();
            frame.buf[i] = Some(AVBuffer::from_bytes(&bytes));
            frame.linesize[i] = (if i == 0 || i == 3 { luma_w } else { chroma_w } * 2) as i32;
        }
        Ok(frame)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_picture(
        &self,
        buf: &[u8],
        planes: &mut [Vec<u16>],
        (luma_w, chroma_w): (usize, usize),
        frame_type: u8,
        is444: bool,
        is12: bool,
        qmat_luma_b: &[u8; 64],
        qmat_chroma_b: &[u8; 64],
        scan: &[u8; 64],
        mb_width: usize,
        mb_height: usize,
        first_field: bool,
        frame: &AVFrame,
    ) -> Result<usize, i32> {
        if buf.is_empty() {
            return Err(AVERROR_INVALIDDATA); //11);
        }
        let hdr_size = (buf[0] >> 3) as usize;
        if hdr_size < 8 || hdr_size > buf.len() {
            return Err(AVERROR_INVALIDDATA); //12);
        }
        let pic_data_size = rb32(buf, 1);
        if pic_data_size > buf.len() {
            return Err(AVERROR_INVALIDDATA); //13);
        }
        let log2_w = (buf[7] >> 4) as u32;
        let log2_h = buf[7] & 0xF;
        if log2_w > 3 || log2_h != 0 {
            return Err(AVERROR_INVALIDDATA); //14);
        }
        let slice_mb_width = 1usize << log2_w;
        let slice_count = mb_height * ((mb_width >> log2_w) + (mb_width & (slice_mb_width - 1)).count_ones() as usize);
        if slice_count == 0 || hdr_size + slice_count * 2 > buf.len() {
            return Err(AVERROR_INVALIDDATA); //15);
        }
        let index_ptr = hdr_size;
        let mut data_ptr = index_ptr + slice_count * 2;
        let mut slices: Vec<Slice> = Vec::with_capacity(slice_count);
        let mut mb_x = 0usize;
        let mut mb_y = 0usize;
        let mut slice_mb_count = slice_mb_width;
        for i in 0..slice_count {
            let off = data_ptr;
            data_ptr += rb16(buf, index_ptr + i * 2);
            while mb_width - mb_x < slice_mb_count {
                slice_mb_count >>= 1;
            }
            let size = data_ptr - off;
            if size < 6 {
                return Err(AVERROR_INVALIDDATA); //16);
            }
            slices.push(Slice { mb_x, mb_y, mb_count: slice_mb_count, off, size });
            mb_x += slice_mb_count;
            if mb_x == mb_width {
                slice_mb_count = slice_mb_width;
                mb_x = 0;
                mb_y += 1;
            }
            if data_ptr > buf.len() {
                return Err(AVERROR_INVALIDDATA); //17);
            }
        }
        if mb_x != 0 || mb_y != mb_height {
            return Err(AVERROR_INVALIDDATA); //18);
        }
        let interlaced = frame_type != 0;
        let luma_stride = if interlaced { luma_w * 2 } else { luma_w };
        let chroma_stride = if interlaced { chroma_w * 2 } else { chroma_w };
        let mb_x_shift = if is444 { 5 } else { 4 };
        let log2_chroma = if is444 { 2 } else { 1 };
        let top_first = frame.flags & 2 != 0;
        for s in &slices {
            let hdr = buf[s.off] >> 3;
            if (hdr as usize) > s.size {
                return Err(AVERROR_INVALIDDATA); //19);
            }
            let qscale = (buf[s.off + 1] as i32).clamp(1, 224);
            let q = if qscale > 128 { (qscale - 96) << 2 } else { qscale };
            let y_size = rb16(buf, s.off + 2);
            let u_size = rb16(buf, s.off + 4);
            let mut v_size = (s.size as i32 - y_size as i32 - u_size as i32 - hdr as i32) as usize;
            if hdr > 7 {
                v_size = rb16(buf, s.off + 6);
            }
            let base_bytes = s.off + hdr as usize;
            if y_size + u_size + v_size + hdr as usize > s.size {
                return Err(AVERROR_INVALIDDATA); //20);
            }
            let a_size = s.size - y_size - u_size - v_size - hdr as usize;
            let mut qmat_l = [0i16; 64];
            let mut qmat_c = [0i16; 64];
            for i in 0..64 {
                qmat_l[i] = (qmat_luma_b[i] as i32 * q) as i16;
                qmat_c[i] = (qmat_chroma_b[i] as i32 * q) as i16;
            }
            let mut y_off = (s.mb_y << 4) * luma_stride + (s.mb_x << 5);
            let mut u_off = (s.mb_y << 4) * chroma_stride + (s.mb_x << mb_x_shift);
            let mut v_off = u_off;
            if interlaced && (first_field ^ top_first) {
                y_off += luma_w;
                u_off += chroma_w;
                v_off += chroma_w;
            }
            decode_slice_luma(&mut planes[0], luma_stride, y_off, &buf[base_bytes..base_bytes + y_size], s.mb_count, &qmat_l, is12, scan)?;
            decode_slice_chroma(&mut planes[1], chroma_stride, u_off, &buf[base_bytes + y_size..base_bytes + y_size + u_size], s.mb_count, &qmat_c, is12, scan, log2_chroma)?;
            decode_slice_chroma(&mut planes[2], chroma_stride, v_off, &buf[base_bytes + y_size + u_size..base_bytes + y_size + u_size + v_size], s.mb_count, &qmat_c, is12, scan, log2_chroma)?;
            if planes.len() > 3 && a_size > 0 {
                decode_slice_alpha(&mut planes[3], luma_stride, y_off, &buf[base_bytes + y_size + u_size + v_size..base_bytes + y_size + u_size + v_size + a_size], s.mb_count, is12);
            }
        }
        Ok(pic_data_size)
    }
}

impl Decoder for ProresDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
        self.codec_tag = par.codec_tag;
        self.bits_per_coded = par.bits_per_coded_sample;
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
                    return Err(AVERROR_INVALIDDATA); //21);
                }
                let mut frame = self.decode_frame_inner(pkt.data())?;
                frame.pts = pkt.pts;
                frame.time_base = pkt.time_base;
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
        AV_CODEC_ID_PRORES
    }
    fn name(&self) -> &'static str {
        "prores"
    }
}
