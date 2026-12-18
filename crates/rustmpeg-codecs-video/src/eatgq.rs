//! Electronic Arts TGQ video decoder - literal port of
//! `libavcodec/eatgq.c`, including the EA IDCT from `libavcodec/eaidct.c`.
//!
//! YUV420P output. Each macroblock is either DC-only (several packing
//! modes), a 16x16 motion-compensated copy from the previous frame, or a
//! full bit-coded block set decoded with the EA IDCT. The quantiser is
//! rebuilt per frame from the frame's quant byte and `ff_inv_aanscales`.
//!
//! `GetByteContext` checked/unchecked accessors are modelled explicitly:
//! unchecked reads advance past the end and yield 0 (C reads padded
//! memory), checked reads clamp. Every pixel write is bounds-checked, so
//! malformed input can never panic.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TGQ;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_YUV420P;
use rustmpeg_util::{AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

use crate::mpeg12_tables::ZIGZAG_DIRECT;

/// `AVERROR(EINVAL)` (ff_set_dimensions failure).
const AVERROR_EINVAL: i32 = -22;

/// `av_image_check_size()` for the dimensions this decoder accepts.
fn image_check_size(w: i32, h: i32) -> Result<(), i32> {
    let w = i64::from(w);
    let h = i64::from(h);
    let stride = 8 * w + 128 * 8;
    if w <= 0
        || h <= 0
        || w > i64::from(i32::MAX)
        || h > i64::from(i32::MAX)
        || stride >= i64::from(i32::MAX)
        || stride * (h + 128) >= i64::from(i32::MAX)
    {
        return Err(AVERROR_EINVAL);
    }
    Ok(())
}

/// `ff_inv_aanscales` (libavcodec/aandcttab.c).
const INV_AANSCALES: [u16; 64] = [
    4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 2953, 2129, 2260, 2511, 2953, 3759, 5457,
    10703, 3135, 2260, 2399, 2666, 3135, 3990, 5793, 11363, 3483, 2511, 2666, 2962, 3483, 4433,
    6436, 12625, 4096, 2953, 3135, 3483, 4096, 5213, 7568, 14846, 5213, 3759, 3990, 4433, 5213,
    6635, 9633, 18895, 7568, 5457, 5793, 6436, 7568, 9633, 13985, 27432, 14846, 10703, 11363,
    12625, 14846, 18895, 27432, 53809,
];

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

/// `IDCT_TRANSFORM` for one 8-point vector (EA constants:
/// `ASQRT=181`, `A4=669`, `A2=277`, `A5=196`).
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

#[inline]
fn rl32(buf: &[u8], pos: usize) -> u32 {
    u32::from_le_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
        buf.get(pos + 2).copied().unwrap_or(0),
        buf.get(pos + 3).copied().unwrap_or(0),
    ])
}

/// `GetByteContext` with bytestream2 checked/unchecked semantics.
struct GetByteCtx<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> GetByteCtx<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    /// `bytestream2_get_bytes_left` (may go negative like the C pointer
    /// difference when an unchecked skip ran past the end).
    fn bytes_left(&self) -> isize {
        self.buf.len() as isize - self.pos as isize
    }

    /// `bytestream2_get_byte` (checked: clamps at the end, returns 0).
    fn get_byte(&mut self) -> u8 {
        if self.bytes_left() < 1 {
            self.pos = self.buf.len();
            return 0;
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        b
    }

    /// `bytestream2_get_byteu` (unchecked: reads padded memory, advances).
    fn get_byteu(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos = self.pos.saturating_add(1);
        b
    }

    /// `bytestream2_skipu`.
    fn skipu(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n);
    }

    /// `bytestream2_skip` (checked: clamps at the end).
    fn skip(&mut self, n: usize) {
        let left = self.bytes_left().max(0) as usize;
        self.pos += n.min(left);
    }

    /// `bytestream2_get_buffer` (checked: returns the bytes copied).
    fn get_buffer(&mut self, dst: &mut [u8]) -> usize {
        let left = self.bytes_left().max(0) as usize;
        let n = dst.len().min(left);
        if n == 0 {
            return 0;
        }
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        n
    }
}

/// Electronic Arts TGQ decoder.
#[derive(Debug)]
pub struct TgqDecoder {
    width: i32,
    height: i32,
    qtable: [i32; 64],
    last_frame: Option<AVFrame>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for TgqDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            qtable: [0; 64],
            last_frame: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl TgqDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `tgq_calculate_qtable`.
    fn calculate_qtable(&mut self, quant: i32) {
        let a = (14 * (100 - quant)) / 100 + 1;
        let b = (11 * (100 - quant)) / 100 + 4;
        for j in 0..8 {
            for i in 0..8 {
                self.qtable[j * 8 + i] = ((a * (j as i32 + i as i32) / (7 + 7) + b)
                    * INV_AANSCALES[j * 8 + i] as i32)
                    >> (14 - 4);
            }
        }
    }

    /// `tgq_decode_block`.
    fn decode_block(
        qtable: &[i32; 64],
        block: &mut [i16; 64],
        gb: &mut GetBitContext,
    ) -> Result<(), i32> {
        let scantable = &ZIGZAG_DIRECT;
        block[0] = (gb.get_sbits_le(8).wrapping_mul(qtable[0])) as i16;
        let mut i = 1usize;
        while i < 64 {
            match gb.show_bits_le(3) {
                4 => {
                    if i >= 63 {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    block[scantable[i] as usize] = 0;
                    i += 1;
                    // fallthrough
                    block[scantable[i] as usize] = 0;
                    i += 1;
                    gb.skip_bits(3);
                }
                0 => {
                    block[scantable[i] as usize] = 0;
                    i += 1;
                    gb.skip_bits(3);
                }
                5 | 1 => {
                    gb.skip_bits(2);
                    let value = gb.get_bits_le(6) as usize;
                    if value > 64 - i {
                        return Err(AVERROR_INVALIDDATA);
                    }
                    for _ in 0..value {
                        block[scantable[i] as usize] = 0;
                        i += 1;
                    }
                }
                6 => {
                    gb.skip_bits(3);
                    block[scantable[i] as usize] = (-qtable[scantable[i] as usize]) as i16;
                    i += 1;
                }
                2 => {
                    gb.skip_bits(3);
                    block[scantable[i] as usize] = qtable[scantable[i] as usize] as i16;
                    i += 1;
                }
                _ => {
                    // 7 (111b) or 3 (011b)
                    gb.skip_bits(2);
                    if gb.show_bits_le(6) == 0x3F {
                        gb.skip_bits(6);
                        block[scantable[i] as usize] =
                            (gb.get_sbits_le(8).wrapping_mul(qtable[scantable[i] as usize])) as i16;
                    } else {
                        block[scantable[i] as usize] =
                            (gb.get_sbits_le(6).wrapping_mul(qtable[scantable[i] as usize])) as i16;
                    }
                    i += 1;
                }
            }
        }
        block[0] = block[0].wrapping_add(128 << 4);
        Ok(())
    }

    /// `tgq_dconly`.
    fn dconly(&self, dst: &mut [u8], stride: usize, dc: i32) {
        let level = clip_uint8((dc.wrapping_mul(self.qtable[0]).wrapping_add(2056)) >> 4);
        for j in 0..8 {
            for x in 0..8 {
                if let Some(p) = dst.get_mut(j * stride + x) {
                    *p = level;
                }
            }
        }
    }

    /// `tgq_idct_put_mb`.
    fn idct_put_mb(&self, block: &mut [[i16; 64]; 6], frame: &mut AVFrame, mb_x: usize, mb_y: usize) {
        let ls0 = frame.linesize[0].max(0) as usize;
        let ls1 = frame.linesize[1].max(0) as usize;
        let ls2 = frame.linesize[2].max(0) as usize;
        let oy = mb_y * 16 * ls0 + mb_x * 16;
        let ocb = mb_y * 8 * ls1 + mb_x * 8;
        let ocr = mb_y * 8 * ls2 + mb_x * 8;
        {
            let dst = frame.plane_mut(0);
            let len = dst.len();
            ea_idct_put(&mut dst[oy.min(len)..], ls0, &mut block[0]);
            ea_idct_put(&mut dst[(oy + 8).min(len)..], ls0, &mut block[1]);
            ea_idct_put(&mut dst[(oy + 8 * ls0).min(len)..], ls0, &mut block[2]);
            ea_idct_put(&mut dst[(oy + 8 * ls0 + 8).min(len)..], ls0, &mut block[3]);
        }
        {
            let dst = frame.plane_mut(1);
            let len = dst.len();
            ea_idct_put(&mut dst[ocb.min(len)..], ls1, &mut block[4]);
        }
        {
            let dst = frame.plane_mut(2);
            let len = dst.len();
            ea_idct_put(&mut dst[ocr.min(len)..], ls2, &mut block[5]);
        }
    }

    /// `tgq_idct_put_mb_dconly`.
    fn idct_put_mb_dconly(&self, frame: &mut AVFrame, mb_x: usize, mb_y: usize, dc: &[i8; 6]) {
        let ls0 = frame.linesize[0].max(0) as usize;
        let ls1 = frame.linesize[1].max(0) as usize;
        let ls2 = frame.linesize[2].max(0) as usize;
        let oy = mb_y * 16 * ls0 + mb_x * 16;
        let ocb = mb_y * 8 * ls1 + mb_x * 8;
        let ocr = mb_y * 8 * ls2 + mb_x * 8;
        {
            let dst = frame.plane_mut(0);
            let len = dst.len();
            for (k, off) in [0usize, 8, 8 * ls0, 8 * ls0 + 8].iter().enumerate() {
                let o = (oy + off).min(len);
                self.dconly(&mut dst[o..], ls0, dc[k] as i32);
            }
        }
        {
            let dst = frame.plane_mut(1);
            let len = dst.len();
            let o = ocb.min(len);
            self.dconly(&mut dst[o..], ls1, dc[4] as i32);
        }
        {
            let dst = frame.plane_mut(2);
            let len = dst.len();
            let o = ocr.min(len);
            self.dconly(&mut dst[o..], ls2, dc[5] as i32);
        }
    }

    fn copy_block(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, n: usize) {
        for j in 0..n {
            for i in 0..n {
                if let Some(s) = src.get(j * sstride + i) {
                    if let Some(d) = dst.get_mut(j * dstride + i) {
                        *d = *s;
                    }
                }
            }
        }
    }

    /// `tgq_decode_mb`.
    fn decode_mb(
        &mut self,
        gbyte: &mut GetByteCtx,
        frame: &mut AVFrame,
        mb_y: usize,
        mb_x: usize,
    ) -> Result<(), i32> {
        let mode = gbyte.get_byte() as i32;
        if mode > 12 {
            let left = gbyte.bytes_left().max(0) as usize;
            let len = left.min(mode as usize);
            let gb_buf = &gbyte.buf[gbyte.pos.min(gbyte.buf.len())..][..len];
            let mut gb = GetBitContext::init_get_bits(gb_buf);
            let mut blocks = [[0i16; 64]; 6];
            for blk in blocks.iter_mut() {
                Self::decode_block(&self.qtable, blk, &mut gb)?;
            }
            self.idct_put_mb(&mut blocks, frame, mb_x, mb_y);
            gbyte.skip(mode as usize);
        } else {
            let mut dc = [0i8; 6];
            if mode == 1 {
                let mv = gbyte.get_byte();
                let mut mv_x = (mv >> 4) as i32;
                let mut mv_y = (mv & 0x0F) as i32;
                let Some(last) = self.last_frame.as_ref() else {
                    return Err(-1);
                };
                if mv_x >= 8 {
                    mv_x -= 16;
                }
                if mv_y >= 8 {
                    mv_y -= 16;
                }
                let x = mb_x as i32 * 16 - mv_x;
                let y = mb_y as i32 * 16 - mv_y;
                if x < 0 || x + 16 > self.width || y < 0 || y + 16 > self.height {
                    return Err(-1);
                }
                let (x, y) = (x as usize, y as usize);
                let sls0 = last.linesize[0].max(0) as usize;
                let sls1 = last.linesize[1].max(0) as usize;
                let dl0 = frame.linesize[0].max(0) as usize;
                let dl1 = frame.linesize[1].max(0) as usize;
                let dl2 = frame.linesize[2].max(0) as usize;
                let doff = mb_y * 16 * dl0 + mb_x * 16;
                let soff = y * sls0 + x;
                {
                    let src = last.plane(0);
                    let dst = frame.plane_mut(0);
                    let dlen = dst.len();
                    let slen = src.len();
                    Self::copy_block(
                        &mut dst[doff.min(dlen)..],
                        dl0,
                        &src[soff.min(slen)..],
                        sls0,
                        16,
                    );
                }
                for p in 1..3 {
                    let doff = mb_y * 8 * if p == 1 { dl1 } else { dl2 } + mb_x * 8;
                    let sls = if p == 1 { sls1 } else { last.linesize[2].max(0) as usize };
                    let soff = (y >> 1) * sls + (x >> 1);
                    let src = last.plane(p);
                    let dst = frame.plane_mut(p);
                    let dstride = if p == 1 { dl1 } else { dl2 };
                    let dlen = dst.len();
                    let slen = src.len();
                    Self::copy_block(
                        &mut dst[doff.min(dlen)..],
                        dstride,
                        &src[soff.min(slen)..],
                        sls,
                        8,
                    );
                }
                frame.flags &= !rustmpeg_util::frame::frame_flag::KEY;
                return Ok(());
            } else if mode == 3 {
                let v = gbyte.get_byte() as i8;
                dc[0] = v;
                dc[1] = v;
                dc[2] = v;
                dc[3] = v;
                dc[4] = gbyte.get_byte() as i8;
                dc[5] = gbyte.get_byte() as i8;
            } else if mode == 6 {
                let mut raw = [0u8; 6];
                if gbyte.get_buffer(&mut raw) != 6 {
                    return Err(AVERROR_INVALIDDATA);
                }
                for (d, r) in dc.iter_mut().zip(raw.iter()) {
                    *d = *r as i8;
                }
            } else if mode == 12 {
                for d in dc.iter_mut() {
                    *d = gbyte.get_byte() as i8;
                    gbyte.skip(1);
                }
            } else {
                return Err(-1);
            }
            self.idct_put_mb_dconly(frame, mb_x, mb_y, &dc);
        }
        Ok(())
    }

    fn get_buffer(&self) -> Result<AVFrame, i32> {
        image_check_size(self.width, self.height)?;
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        if w == 0 || h == 0 || w.checked_mul(h).is_none() {
            return Err(AVERROR_INVALIDDATA);
        }
        let cw = (w + 1) >> 1;
        let ch = (h + 1) >> 1;
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_YUV420P;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = self.width;
        frame.linesize[1] = cw as i32;
        frame.linesize[2] = cw as i32;
        frame.buf[0] = Some(AVBuffer::new(w * h));
        frame.buf[1] = Some(AVBuffer::new(cw * ch));
        frame.buf[2] = Some(AVBuffer::new(cw * ch));
        Ok(frame)
    }

    fn decode_inner(&mut self, data: &[u8]) -> Result<AVFrame, i32> {
        if data.len() < 16 {
            return Err(AVERROR_INVALIDDATA);
        }
        let big_endian = rl32(data, 4) > 0x000F_FFFF;
        let mut gbyte = GetByteCtx::new(&data[8..]);

        let w = if big_endian {
            let hb = |g: &mut GetByteCtx| {
                let a = g.get_byteu() as i32;
                let b = g.get_byteu() as i32;
                (a << 8) | b
            };
            let w = hb(&mut gbyte);
            let h = hb(&mut gbyte);
            (w, h)
        } else {
            let a = gbyte.get_byteu() as i32;
            let b = gbyte.get_byteu() as i32;
            let w = a | (b << 8);
            let a = gbyte.get_byteu() as i32;
            let b = gbyte.get_byteu() as i32;
            let h = a | (b << 8);
            (w, h)
        };
        let (width, height) = w;

        if self.width != width || self.height != height {
            self.last_frame = None;
            image_check_size(width, height)?;
            self.width = width;
            self.height = height;
        }

        self.calculate_qtable(gbyte.get_byteu() as i32);
        gbyte.skipu(3);

        let mb_width = (((self.width as i64 + 15) & !15) >> 4) as i32;
        let mb_height = (((self.height as i64 + 15) & !15) >> 4) as i32;
        if gbyte.bytes_left() < (mb_width * mb_height) as isize {
            return Err(AVERROR_INVALIDDATA);
        }

        let mut frame = self.get_buffer()?;
        frame.flags |= rustmpeg_util::frame::frame_flag::KEY;
        for y in 0..mb_height as usize {
            for x in 0..mb_width as usize {
                if self.decode_mb(&mut gbyte, &mut frame, y, x).is_err() {
                    return Err(AVERROR_INVALIDDATA);
                }
            }
        }

        self.last_frame = Some(frame.clone_ref());
        Ok(frame)
    }
}

impl Decoder for TgqDecoder {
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
                if !self.opened {
                    return Err(AVERROR_INVALIDDATA);
                }
                let frame = self.decode_inner(pkt.data())?;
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
        self.last_frame = None;
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TGQ
    }

    fn name(&self) -> &'static str {
        "eatgq"
    }
}
