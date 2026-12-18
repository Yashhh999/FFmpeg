//! Electronic Arts Madcow Video decoder - literal port of
//! `libavcodec/eamad.c` (release/9.1), including the EA IDCT from
//! `libavcodec/eaidct.c` and the MPEG-1 RL/DC VLC tables.
//!
//! Packets are `MADk` (I), `MADm` (P) or `MADe` (P, "lqp") chunks with an
//! 8-byte preamble, a per-packet quantiser and a byte-swapped (16-bit) bit
//! stream of 8x8 DCT blocks. I-blocks are reconstructed with the EA IDCT;
//! P-blocks are motion compensated from the previous frame. `MADe` frames do
//! not update the reference frame.
//!
//! YUV420P output, planes aligned like `av_frame_get_buffer` (32 bytes), so
//! the unsigned edge guards in `comp_block` see the same offsets as C.

use rustmpeg_bitstream::reader::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_MAD;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVERROR_EOF, AVERROR_INVALIDDATA, AVFrame, AVPacket};
use std::collections::VecDeque;

use crate::mpeg12_tables::{
    MPEG1_INTRA_MATRIX, MPEG1_RL_CODEBITS, MPEG1_RL_EOB, MPEG1_RL_ESC, MPEG12_LEVEL, MPEG12_RUN,
    ZIGZAG_DIRECT,
};

const EA_PREAMBLE_SIZE: usize = 8;
const MADM_TAG: u32 = u32::from_le_bytes(*b"MADm");
const MADE_TAG: u32 = u32::from_le_bytes(*b"MADe");

/// `ff_inv_aanscales` (libavcodec/aandcttab.c).
const INV_AANSCALES: [u16; 64] = [
    4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 2953, 2129, 2260, 2511, 2953, 3759, 5457,
    10703, 3135, 2260, 2399, 2666, 3135, 3990, 5793, 11363, 3483, 2511, 2666, 2962, 3483, 4433,
    6436, 12625, 4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 5213, 3759, 3990, 4433, 5213,
    6635, 9633, 18895, 7568, 5457, 5793, 6436, 7568, 9633, 13985, 27432, 14846, 10703, 11363,
    12625, 14846, 18895, 27432, 53809,
];

// ------------------------------------------------------------- EA IDCT

/// `av_clip_uint8`.
#[inline]
fn clip_uint8(a: i32) -> u8 {
    if (a as u32) < 256 {
        a as u8
    } else if a < 0 {
        0
    } else {
        255
    }
}

/// `IDCT_TRANSFORM` for one 8-point vector (EA constants).
fn idct_8(src: &[i16; 8]) -> [i32; 8] {
    let s = |i: usize| src[i] as i32;
    let a1 = s(1) + s(7);
    let a7 = s(1) - s(7);
    let a5 = s(5) + s(3);
    let a3 = s(5) - s(3);
    let a2 = s(2) + s(6);
    let a6 = (181i32.wrapping_mul(s(2) - s(6))) >> 8;
    let a0 = s(0) + s(4);
    let a4 = s(0) - s(4);
    let t = (473i32.wrapping_mul(a7).wrapping_sub(196i32.wrapping_mul(a3))) >> 9;
    let b0 = t + a1 + a5;
    let b1 = t + ((181i32.wrapping_mul(a1 - a5)) >> 8);
    let b2 = ((473i32.wrapping_mul(a3).wrapping_add(196i32.wrapping_mul(a7))) >> 9)
        + ((181i32.wrapping_mul(a1 - a5)) >> 8);
    let b3 = (473i32.wrapping_mul(a3).wrapping_add(196i32.wrapping_mul(a7))) >> 9;
    [
        a0 + a2 + a6 + b0,
        a4 + a6 + b1,
        a4 - a6 + b2,
        a0 - a2 - a6 + b3,
        a0 - a2 - a6 - b3,
        a4 - a6 - b2,
        a4 + a6 - b1,
        a0 + a2 + a6 - b0,
    ]
}

/// `ea_idct_col`: one column of the 8x8 block (stride 8).
fn ea_idct_col(temp: &mut [i16; 64], i: usize, block: &[i16; 64]) {
    let mut col = [0i16; 8];
    for k in 0..8 {
        col[k] = block[i + k * 8];
    }
    if col[1] | col[2] | col[3] | col[4] | col[5] | col[6] | col[7] == 0 {
        for k in 0..8 {
            temp[i + k * 8] = col[0];
        }
    } else {
        let out = idct_8(&col);
        for k in 0..8 {
            temp[i + k * 8] = out[k] as i16;
        }
    }
}

/// `ff_ea_idct_put_c`.
fn ea_idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    block[0] = block[0].wrapping_add(4);
    let mut temp = [0i16; 64];
    for i in 0..8 {
        ea_idct_col(&mut temp, i, block);
    }
    for i in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&temp[8 * i..8 * i + 8]);
        let out = idct_8(&row);
        for j in 0..8 {
            if let Some(p) = dst.get_mut(i * stride + j) {
                *p = clip_uint8(out[j] >> 4);
            }
        }
    }
}

// --------------------------------------------------------- MPEG-1 VLCs

#[derive(Clone, Copy, Debug)]
struct VlcEntry {
    code: u16,
    len: u8,
    sym: i16,
}

fn build_vlc(codes: &[u16], lens: &[u8], syms: &[i16]) -> Vec<VlcEntry> {
    codes
        .iter()
        .zip(lens)
        .zip(syms)
        .map(|((&code, &len), &sym)| VlcEntry { code, len, sym })
        .collect()
}

fn get_vlc(gb: &mut GetBitContext, tab: &[VlcEntry]) -> i32 {
    let maxlen = tab.iter().map(|e| e.len).max().unwrap_or(0) as u32;
    if maxlen == 0 {
        return -1;
    }
    let bits = gb.show_bits(maxlen as i32);
    for len in 1..=maxlen {
        let prefix = bits >> (maxlen - len);
        for e in tab {
            if e.len as u32 == len && e.code as u32 == prefix {
                gb.skip_bits(len as i32);
                return e.sym as i32;
            }
        }
    }
    -1
}

#[derive(Debug)]
struct Tables {
    rl_mpeg1: Vec<VlcEntry>,
}

impl Tables {
    fn new() -> Self {
        let mut rl_codes = [0u16; 113];
        let mut rl_lens = [0u8; 113];
        for i in 0..111 {
            rl_codes[i] = MPEG1_RL_CODEBITS[2 * i];
            rl_lens[i] = MPEG1_RL_CODEBITS[2 * i + 1] as u8;
        }
        rl_codes[111] = MPEG1_RL_ESC.0;
        rl_lens[111] = MPEG1_RL_ESC.1;
        rl_codes[112] = MPEG1_RL_EOB.0;
        rl_lens[112] = MPEG1_RL_EOB.1;
        let mut rl_syms = [0i16; 113];
        for (i, s) in rl_syms.iter_mut().enumerate() {
            *s = i as i16;
        }
        Self {
            rl_mpeg1: build_vlc(&rl_codes, &rl_lens, &rl_syms),
        }
    }
}

/// `GET_RL_VLC` result: (level, run) - EOB is (127, 0), escape (0, 65).
fn get_rl(gb: &mut GetBitContext, tab: &[VlcEntry]) -> (i32, i32) {
    let sym = get_vlc(gb, tab);
    match sym {
        0..=110 => (
            MPEG12_LEVEL[sym as usize] as i32,
            MPEG12_RUN[sym as usize] as i32 + 1,
        ),
        111 => (0, 65),
        112 => (127, 0),
        _ => (64, 65), // MAX_LEVEL
    }
}

/// `SHOW_SBITS(re, gb, 1)`.
fn show_sbits1(gb: &GetBitContext) -> i32 {
    let v = gb.show_bits(1) as i32;
    (v << 31) >> 31
}

// ------------------------------------------------------------- decoder

#[derive(Debug, Clone, Default)]
struct RefFrame {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    y_stride: usize,
    c_stride: usize,
    height: i32,
}

/// Electronic Arts Madcow decoder (`ff_eamad_decoder`).
#[derive(Debug)]
pub struct EamadDecoder {
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
    width: i32,
    height: i32,
    last_frame: Option<RefFrame>,
    block: [i16; 64],
    quant_matrix: [u16; 64],
    tables: Tables,
}

impl Default for EamadDecoder {
    fn default() -> Self {
        Self {
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
            width: 0,
            height: 0,
            last_frame: None,
            block: [0; 64],
            quant_matrix: [0; 64],
            tables: Tables::new(),
        }
    }
}

impl EamadDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `calc_quant_matrix`.
    fn calc_quant_matrix(&mut self, qscale: i32) {
        self.quant_matrix[0] =
            ((u32::from(INV_AANSCALES[0]) * u32::from(MPEG1_INTRA_MATRIX[0])) >> 11) as u16;
        for i in 1..64 {
            self.quant_matrix[i] = ((i64::from(INV_AANSCALES[i])
                * i64::from(MPEG1_INTRA_MATRIX[i])
                * i64::from(qscale)
                + 32)
                >> 10) as u16;
        }
    }

    /// `decode_block_intra` - the EA RL decoder (escaped level/run differ
    /// from the MPEG-1 one).
    fn decode_block_intra(
        gb: &mut GetBitContext,
        tables: &Tables,
        quant_matrix: &[u16; 64],
        block: &mut [i16; 64],
    ) -> i32 {
        let qm = |j: usize| quant_matrix[j] as i16 as i32;

        block[0] = ((128 + gb.get_sbits(8)).wrapping_mul(qm(0))) as i16;

        let mut i: i32 = 0;
        loop {
            let (level, run) = get_rl(gb, &tables.rl_mpeg1);
            let mut level = level;
            let j: usize;
            if level == 127 {
                break;
            } else if level != 0 {
                i += run;
                if i > 63 {
                    return -1;
                }
                j = ZIGZAG_DIRECT[i as usize] as usize;
                level = level.wrapping_mul(qm(j)) >> 4;
                level = level.wrapping_sub(1) | 1;
                let s = show_sbits1(gb);
                level = (level ^ s).wrapping_sub(s);
                gb.skip_bits(1);
            } else {
                // escape
                level = gb.get_sbits(10);
                let run = gb.get_bits(6) as i32 + 1;
                i += run;
                if i > 63 {
                    return -1;
                }
                j = ZIGZAG_DIRECT[i as usize] as usize;
                if level < 0 {
                    level = -level;
                    level = level.wrapping_mul(qm(j)) >> 4;
                    level = level.wrapping_sub(1) | 1;
                    level = -level;
                } else {
                    level = level.wrapping_mul(qm(j)) >> 4;
                    level = level.wrapping_sub(1) | 1;
                }
            }
            block[j] = level as i16;
        }
        0
    }

    /// `decode_motion`.
    fn decode_motion(gb: &mut GetBitContext) -> i32 {
        let mut value = 0;
        if gb.get_bits1() != 0 {
            if gb.get_bits1() != 0 {
                value = -17;
            }
            value += gb.get_bits(4) as i32 + 1;
        }
        value
    }

    /// `comp`: 8x8 copy with an additive offset, clipped to u8.
    fn comp(dst: &mut [u8], dst_stride: usize, src: &[u8], src_stride: usize, add: i32) {
        for j in 0..8 {
            for i in 0..8 {
                let s = src.get(j * src_stride + i).copied().unwrap_or(0) as i32;
                if let Some(d) = dst.get_mut(j * dst_stride + i) {
                    *d = clip_uint8(s.wrapping_add(add));
                }
            }
        }
    }

    /// `comp_block` - motion compensation of one 8x8 block from the
    /// reference frame. Offsets are unsigned in C; keep the wrapping.
    #[allow(clippy::too_many_arguments)]
    fn comp_block(
        last: &RefFrame,
        out_y: &mut [u8],
        out_u: &mut [u8],
        out_v: &mut [u8],
        y_stride: usize,
        c_stride: usize,
        mb_x: i32,
        mb_y: i32,
        j: usize,
        mv_x: i32,
        mv_y: i32,
        add: i32,
    ) {
        if j < 4 {
            let offset = (mb_y * 16 + ((j as i32 & 2) << 2) + mv_y)
                .wrapping_mul(last.y_stride as i32)
                .wrapping_add(mb_x * 16)
                .wrapping_add((j as i32 & 1) << 3)
                .wrapping_add(mv_x) as u32;
            let guard =
                ((last.height - 7) * last.y_stride as i32 - 7) as u32;
            if offset >= guard {
                return;
            }
            let d = (mb_y as usize * 16 + ((j & 2) << 2)) * y_stride
                + mb_x as usize * 16
                + ((j & 1) << 3);
            if d >= out_y.len() {
                return;
            }
            Self::comp(
                &mut out_y[d..],
                y_stride,
                &last.y[offset as usize..],
                last.y_stride,
                add,
            );
        } else {
            let index = j - 3;
            let (plane, h, stride) = match index {
                1 => (&last.u, last.height / 2, last.c_stride),
                2 => (&last.v, last.height / 2, last.c_stride),
                _ => return,
            };
            let offset = (mb_y * 8 + mv_y / 2)
                .wrapping_mul(stride as i32)
                .wrapping_add(mb_x * 8)
                .wrapping_add(mv_x / 2) as u32;
            let guard = ((h - 7) * stride as i32 - 7) as u32;
            if offset >= guard {
                return;
            }
            let dst_plane = if index == 1 { out_u } else { out_v };
            let d = mb_y as usize * 8 * c_stride + mb_x as usize * 8;
            if d >= dst_plane.len() {
                return;
            }
            Self::comp(
                &mut dst_plane[d..],
                c_stride,
                &plane[offset as usize..],
                stride,
                add,
            );
        }
    }

    /// `decode_mb`.
    #[allow(clippy::too_many_arguments)]
    fn decode_mb(
        &mut self,
        gb: &mut GetBitContext,
        out_y: &mut [u8],
        out_u: &mut [u8],
        out_v: &mut [u8],
        y_stride: usize,
        c_stride: usize,
        inter: bool,
        mb_x: i32,
        mb_y: i32,
    ) -> Result<(), i32> {
        let mut mv_map = 0i32;
        let mut mv_x = 0i32;
        let mut mv_y = 0i32;
        if inter {
            // decode210
            let v = if gb.get_bits1() != 0 {
                0
            } else {
                2 - gb.get_bits1() as i32
            };
            if v < 2 {
                mv_map = if v != 0 { gb.get_bits(6) as i32 } else { 63 };
                mv_x = Self::decode_motion(gb);
                mv_y = Self::decode_motion(gb);
            }
        }
        for j in 0..6usize {
            if mv_map & (1 << j) != 0 {
                let add = 2 * Self::decode_motion(gb);
                if let Some(last) = &self.last_frame {
                    Self::comp_block(
                        last,
                        out_y,
                        out_u,
                        out_v,
                        y_stride,
                        c_stride,
                        mb_x,
                        mb_y,
                        j,
                        mv_x,
                        mv_y,
                        add,
                    );
                }
            } else {
                self.block = [0i16; 64];
                if Self::decode_block_intra(
                    gb,
                    &self.tables,
                    &self.quant_matrix,
                    &mut self.block,
                ) < 0
                {
                    return Err(AVERROR_INVALIDDATA);
                }
                self.idct_put(out_y, out_u, out_v, y_stride, c_stride, mb_x, mb_y, j);
            }
        }
        Ok(())
    }

    /// `idct_put`.
    #[allow(clippy::too_many_arguments)]
    fn idct_put(
        &mut self,
        out_y: &mut [u8],
        out_u: &mut [u8],
        out_v: &mut [u8],
        y_stride: usize,
        c_stride: usize,
        mb_x: i32,
        mb_y: i32,
        j: usize,
    ) {
        if j < 4 {
            let d = (mb_y as usize * 16 + ((j & 2) << 2)) * y_stride
                + mb_x as usize * 16
                + ((j & 1) << 3);
            if d < out_y.len() {
                ea_idct_put(&mut out_y[d..], y_stride, &mut self.block);
            }
        } else {
            let index = j - 3;
            let (plane, stride) = match index {
                1 => (out_u, c_stride),
                2 => (out_v, c_stride),
                _ => return,
            };
            let d = mb_y as usize * 8 * stride + mb_x as usize * 8;
            if d < plane.len() {
                ea_idct_put(&mut plane[d..], stride, &mut self.block);
            }
        }
    }

    fn decode(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if !self.opened {
            return Err(AVERROR_INVALIDDATA);
        }
        if data.len() < EA_PREAMBLE_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut pos = 0usize;
        let chunk_type = u32::from_le_bytes(
            data[pos..pos + 4].try_into().unwrap(),
        );
        pos += 4;
        let inter = chunk_type == MADM_TAG || chunk_type == MADE_TAG;
        pos += 10;
        if pos + 2 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        // framerate denominator/numerator (av_reduce) - not part of the
        // frame output contract.
        let _fps = u16::from_le_bytes([data[pos], data[pos + 1]]);
        pos += 2;
        if pos + 4 > data.len() {
            return Err(AVERROR_INVALIDDATA);
        }
        let width = i32::from(u16::from_le_bytes([data[pos], data[pos + 1]]));
        pos += 2;
        let height = i32::from(u16::from_le_bytes([data[pos], data[pos + 1]]));
        pos += 2;
        pos += 1;
        let qscale = data.get(pos).copied().unwrap_or(0) as i32;
        pos += 1;
        pos += 2;
        self.calc_quant_matrix(qscale);
        if data.len().saturating_sub(pos) < 2 {
            return Err(AVERROR_INVALIDDATA);
        }
        if width < 16 || height < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        if self.width != width || self.height != height {
            self.last_frame = None;
            let bytes_left = (data.len() - pos) as i64;
            if (i64::from(width) * i64::from(height)) / 2048 * 7 > bytes_left {
                return Err(AVERROR_INVALIDDATA);
            }
            self.width = width;
            self.height = height;
        }
        let wu = width as usize;
        let hu = height as usize;
        let y_stride = align32(wu);
        let cw = (wu + 1) / 2;
        let ch = (hu + 1) / 2;
        let c_stride = align32(cw);

        if inter && self.last_frame.is_none() {
            let last = RefFrame {
                y: vec![0u8; y_stride * hu],
                u: vec![0x80u8; c_stride * ch],
                v: vec![0x80u8; c_stride * ch],
                y_stride,
                c_stride,
                height,
            };
            self.last_frame = Some(last);
        }

        // bswap16_buf over the remaining payload, zero padded.
        let tail = &data[pos..];
        let mut swapped = vec![0u8; tail.len()];
        let n = tail.len() / 2;
        for i in 0..n {
            swapped[2 * i] = tail[2 * i + 1];
            swapped[2 * i + 1] = tail[2 * i];
        }
        if tail.len() % 2 == 1 {
            swapped[tail.len() - 1] = tail[tail.len() - 1];
        }

        let mut out_y = vec![0u8; y_stride * hu];
        let mut out_u = vec![0u8; c_stride * ch];
        let mut out_v = vec![0u8; c_stride * ch];

        let mut gb = GetBitContext::init_get_bits(&swapped);
        let mbw = (width + 15) / 16;
        let mbh = (height + 15) / 16;
        for mb_y in 0..mbh {
            for mb_x in 0..mbw {
                self.decode_mb(
                    &mut gb, &mut out_y, &mut out_u, &mut out_v, y_stride, c_stride, inter,
                    mb_x, mb_y,
                )?;
            }
        }

        let mut frame = AVFrame::new();
        frame.width = width;
        frame.height = height;
        frame.format = AV_PIX_FMT_YUV420P;
        frame.linesize[0] = y_stride as i32;
        frame.linesize[1] = c_stride as i32;
        frame.linesize[2] = c_stride as i32;
        frame.buf[0] = Some(AVBuffer::from_bytes(&out_y));
        frame.buf[1] = Some(AVBuffer::from_bytes(&out_u));
        frame.buf[2] = Some(AVBuffer::from_bytes(&out_v));

        if chunk_type != MADE_TAG {
            self.last_frame = Some(RefFrame {
                y: out_y,
                u: out_u,
                v: out_v,
                y_stride,
                c_stride,
                height,
            });
        }
        Ok(frame)
    }
}

/// Align a plane width like `av_frame_get_buffer` (32-byte alignment).
fn align32(v: usize) -> usize {
    (v + 31) & !31
}

impl Decoder for EamadDecoder {
    fn open(&mut self, par: &AVCodecParameters) -> Result<(), i32> {
        self.width = par.width;
        self.height = par.height;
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
        self.last_frame = None;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_MAD
    }

    fn name(&self) -> &'static str {
        "eamad"
    }
}
