//! Electronic Arts TGV video decoder - literal port of
//! `libavcodec/eatgv.c`.
//!
//! PAL8 output. Intra frames are LZ-compressed into a persistent frame
//! buffer; inter frames are 4x4 block copies from a motion-vector codebook,
//! raw block data or a packed block codebook, all carried in the previous
//! frame.
//!
//! `GetByteContext` semantics are preserved (reads past the end return 0 and
//! the position clamps; `av_memcpy_backptr` is the overlapping LZO copy from
//! `rustmpeg-util`). Every pixel write is bounds-checked against the frame,
//! so malformed input can never panic.

use rustmpeg_bitstream::GetBitContext;
use rustmpeg_codec_core::codec_id::AV_CODEC_ID_TGV;
use rustmpeg_codec_core::codec_par::AVCodecParameters;
use rustmpeg_codec_core::traits::{Decoder, AVERROR_EAGAIN};
use rustmpeg_util::pixfmt::AV_PIX_FMT_PAL8;
use rustmpeg_util::{av_memcpy_backptr, AVBuffer, AVFrame, AVPacket, AVERROR_EOF, AVERROR_INVALIDDATA};
use std::collections::VecDeque;

/// `EA_PREAMBLE_SIZE`.
const EA_PREAMBLE_SIZE: usize = 8;
/// `MKTAG('k', 'V', 'G', 'T')`.
const KVGT_TAG: u32 = u32::from_le_bytes(*b"kVGT");
/// `AVPALETTE_COUNT`.
const AVPALETTE_COUNT: usize = 256;
/// `AVPALETTE_SIZE`.
const AVPALETTE_SIZE: usize = 1024;
/// `MIN_CACHE_BITS` (get_bits.h, 32-bit cache).
const MIN_CACHE_BITS: i32 = 25;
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

#[inline]
fn rl16(buf: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
    ])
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

#[inline]
fn rb16(buf: &[u8], pos: usize) -> u16 {
    u16::from_be_bytes([
        buf.get(pos).copied().unwrap_or(0),
        buf.get(pos + 1).copied().unwrap_or(0),
    ])
}

#[inline]
fn rb24(buf: &[u8], pos: usize) -> u32 {
    ((buf.get(pos).copied().unwrap_or(0) as u32) << 16)
        | ((buf.get(pos + 1).copied().unwrap_or(0) as u32) << 8)
        | buf.get(pos + 2).copied().unwrap_or(0) as u32
}

/// Electronic Arts TGV decoder.
#[derive(Debug)]
pub struct TgvDecoder {
    width: i32,
    height: i32,
    palette: [u32; AVPALETTE_COUNT],
    frame_buffer: Vec<u8>,
    mv_codebook: Vec<[i32; 2]>,
    block_codebook: Vec<[u8; 16]>,
    last_frame: Option<AVFrame>,
    queue: VecDeque<AVFrame>,
    flushed: bool,
    opened: bool,
}

impl Default for TgvDecoder {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            palette: [0; AVPALETTE_COUNT],
            frame_buffer: Vec::new(),
            mv_codebook: Vec::new(),
            block_codebook: Vec::new(),
            last_frame: None,
            queue: VecDeque::new(),
            flushed: false,
            opened: false,
        }
    }
}

impl TgvDecoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// `unpack`: LZ-style decompression of an intra frame.
    fn unpack(src: &[u8], dst: &mut [u8], width: usize, height: usize) -> Result<(), i32> {
        let src_end = src.len();
        let dst_end = (width * height).min(dst.len());
        let mut spos = 0usize;
        let mut dpos = 0usize;

        if src.first().copied().unwrap_or(0) & 0x01 != 0 {
            spos += 5;
        } else {
            spos += 2;
        }
        if (src_end as isize) - (spos as isize) < 3 {
            return Err(AVERROR_INVALIDDATA);
        }
        let mut size = rb24(src, spos) as i32;
        spos += 3;

        while size > 0 && spos < src_end {
            let b0 = src.get(spos).copied().unwrap_or(0);
            let mut size1 = (b0 & 3) as i32;
            let size2;
            let mut offset = 0usize;

            if b0 & 0x80 != 0 {
                if b0 & 0x40 != 0 {
                    if b0 & 0x20 != 0 {
                        if b0 < 0xFC {
                            size1 = (((b0 & 31) as i32) + 1) << 2;
                        }
                        spos += 1;
                        size2 = 0;
                    } else {
                        offset = (((b0 & 0x10) as usize) << 12)
                            + rb16(src, spos + 1) as usize
                            + 1;
                        size2 = (((b0 & 0xC) as i32) << 6)
                            + src.get(spos + 3).copied().unwrap_or(0) as i32
                            + 5;
                        spos += 4;
                    }
                } else {
                    size1 = (src.get(spos + 1).copied().unwrap_or(0) as i32 & 0xC0) >> 6;
                    offset = (rb16(src, spos + 1) as usize & 0x3FFF) + 1;
                    size2 = (b0 & 0x3F) as i32 + 4;
                    spos += 3;
                }
            } else {
                offset = (((b0 & 0x60) as usize) << 3)
                    + src.get(spos + 1).copied().unwrap_or(0) as usize
                    + 1;
                size2 = (((b0 & 0x1C) as i32) >> 2) + 3;
                spos += 2;
            }

            /* fetch strip from src */
            if (size1 as isize) > (src_end as isize) - (spos as isize) {
                break;
            }

            if size1 > 0 {
                size -= size1;
                let run = (size1 as usize).min(dst_end.saturating_sub(dpos));
                if spos + run > src.len() || dpos + run > dst.len() {
                    break;
                }
                dst[dpos..dpos + run].copy_from_slice(&src[spos..spos + run]);
                dpos += run;
                spos += run;
            }

            if size2 > 0 {
                if dpos < offset {
                    return Ok(());
                }
                size -= size2;
                let run = (size2 as usize).min(dst_end.saturating_sub(dpos));
                if run > 0 {
                    av_memcpy_backptr(dst, dpos, offset, run);
                    dpos += run;
                }
            }
        }

        Ok(())
    }

    /// `tgv_decode_inter`.
    fn decode_inter(&mut self, frame: &mut AVFrame, buf: &[u8]) -> Result<(), i32> {
        if buf.len() < 12 {
            return Err(AVERROR_INVALIDDATA);
        }
        let num_mvs = rl16(buf, 0) as usize;
        let num_blocks_raw = rl16(buf, 2) as usize;
        let num_blocks_packed = rl16(buf, 4) as usize;
        let vector_bits = rl16(buf, 6) as i32;
        let mut pos = 12usize;

        if vector_bits > MIN_CACHE_BITS || vector_bits == 0 {
            return Err(AVERROR_INVALIDDATA);
        }

        if num_mvs > self.mv_codebook.len() {
            self.mv_codebook.resize(num_mvs, [0; 2]);
        }
        if num_blocks_packed > self.block_codebook.len() {
            self.block_codebook.resize(num_blocks_packed, [0; 16]);
        }

        /* read motion vectors */
        let mvbits = (num_mvs * 2 * 10 + 31) & !31usize;

        let needed = (mvbits >> 3)
            .saturating_add(16 * num_blocks_raw)
            .saturating_add(8 * num_blocks_packed);
        if buf.len().saturating_sub(pos) < needed {
            return Err(AVERROR_INVALIDDATA);
        }

        {
            let mv_bytes = mvbits >> 3;
            let mut gb = GetBitContext::init_get_bits(&buf[pos..pos + mv_bytes]);
            for i in 0..num_mvs {
                self.mv_codebook[i][0] = gb.get_sbits_le(10);
                self.mv_codebook[i][1] = gb.get_sbits_le(10);
            }
        }
        pos += mvbits >> 3;

        /* note ptr to uncompressed blocks */
        let blocks_raw = pos;
        pos += num_blocks_raw * 16;

        /* read compressed blocks */
        let mut gb = GetBitContext::init_get_bits(&buf[pos.min(buf.len())..]);
        for i in 0..num_blocks_packed {
            let mut tmp = [0u32; 4];
            for t in tmp.iter_mut() {
                *t = gb.get_bits_le(8);
            }
            let cb = &mut self.block_codebook[i];
            for j in 0..16 {
                cb[15 - j] = tmp[gb.get_bits_le(2) as usize] as u8;
            }
        }

        if (gb.bits_left() as i64)
            < vector_bits as i64 * (self.height / 4) as i64 * (self.width / 4) as i64
        {
            return Err(AVERROR_INVALIDDATA);
        }

        /* read vectors and build frame */
        let w = self.width.max(0) as usize;
        let h = self.height.max(0) as usize;
        let stride = frame.linesize[0].max(0) as usize;
        let dst = frame.plane_mut(0);
        let last = self.last_frame.as_ref();
        let last_plane: &[u8] = last.map_or(&[], |f| f.plane(0));
        let last_stride = last.map_or(0usize, |f| f.linesize[0].max(0) as usize);

        for y in 0..h / 4 {
            for x in 0..w / 4 {
                let vector = gb.get_bits_le(vector_bits) as usize;
                let (src, src_stride, src_off): (&[u8], usize, usize);
                let mut block = [0u8; 16];
                if vector < num_mvs {
                    let mx = (x * 4) as i32 + self.mv_codebook[vector][0];
                    let my = (y * 4) as i32 + self.mv_codebook[vector][1];
                    if mx < 0 || mx + 4 > self.width || my < 0 || my + 4 > self.height {
                        continue;
                    }
                    src = last_plane;
                    src_stride = last_stride;
                    src_off = mx as usize + my as usize * last_stride;
                } else {
                    let offset = vector - num_mvs;
                    if offset < num_blocks_raw {
                        let o = blocks_raw + 16 * offset;
                        for (j, row) in block.chunks_exact_mut(4).enumerate() {
                            for (i, v) in row.iter_mut().enumerate() {
                                *v = buf.get(o + j * 4 + i).copied().unwrap_or(0);
                            }
                        }
                    } else if offset - num_blocks_raw < num_blocks_packed {
                        block = self.block_codebook[offset - num_blocks_raw];
                    } else {
                        continue;
                    }
                    src = &block;
                    src_stride = 4;
                    src_off = 0;
                }

                for j in 0..4 {
                    let drow = (y * 4 + j) * stride + x * 4;
                    let srow = src_off + j * src_stride;
                    for i in 0..4 {
                        if let Some(s) = src.get(srow + i) {
                            if let Some(d) = dst.get_mut(drow + i) {
                                *d = *s;
                            }
                        }
                    }
                }
            }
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
        let mut frame = AVFrame::new();
        frame.format = AV_PIX_FMT_PAL8;
        frame.width = self.width;
        frame.height = self.height;
        frame.linesize[0] = self.width;
        frame.buf[0] = Some(AVBuffer::new(w * h));
        frame.buf[1] = Some(AVBuffer::new(AVPALETTE_SIZE));
        Ok(frame)
    }

    fn decode_inner(&mut self, data: &[u8]) -> Result<Option<AVFrame>, i32> {
        if data.len() < EA_PREAMBLE_SIZE {
            return Err(AVERROR_INVALIDDATA);
        }
        let chunk_type = rl32(data, 0);
        let mut pos = EA_PREAMBLE_SIZE;

        if chunk_type == KVGT_TAG {
            if data.len() - pos < 12 {
                return Err(AVERROR_INVALIDDATA);
            }
            let w = rl16(data, pos) as i32;
            let h = rl16(data, pos + 2) as i32;
            if self.width != w || self.height != h {
                self.frame_buffer = Vec::new();
                self.last_frame = None;
                image_check_size(w, h)?;
                self.width = w;
                self.height = h;
            }
            let pal_count = rl16(data, pos + 6) as usize;
            pos += 12;
            let mut i = 0usize;
            while i < pal_count && i < AVPALETTE_COUNT && data.len().saturating_sub(pos) >= 3 {
                self.palette[i] = 0xFF00_0000 | rb24(data, pos);
                pos += 3;
                i += 1;
            }
            if data.len().saturating_sub(pos) < 5 {
                return Err(AVERROR_INVALIDDATA);
            }
        }

        let mut frame = self.get_buffer()?;

        let mut pal = [0u8; AVPALETTE_SIZE];
        for (i, v) in self.palette.iter().enumerate() {
            pal[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        frame.buf[1] = Some(AVBuffer::from_bytes(&pal));

        if chunk_type == KVGT_TAG {
            frame.pict_type = rustmpeg_util::frame::picture_type::I;
            let w = self.width.max(0) as usize;
            let h = self.height.max(0) as usize;
            if self.frame_buffer.len() != w * h {
                self.frame_buffer = vec![0u8; w * h];
            }
            Self::unpack(&data[pos..], &mut self.frame_buffer, w, h)?;
            let stride = frame.linesize[0].max(0) as usize;
            let dst = frame.plane_mut(0);
            for y in 0..h {
                let n = w.min(dst.len().saturating_sub(y * stride));
                if n == 0 {
                    break;
                }
                dst[y * stride..y * stride + n]
                    .copy_from_slice(&self.frame_buffer[y * w..y * w + n]);
            }
        } else {
            if self.last_frame.is_none() {
                return Ok(None);
            }
            frame.pict_type = rustmpeg_util::frame::picture_type::P;
            self.decode_inter(&mut frame, &data[pos..])?;
        }

        self.last_frame = Some(frame.clone_ref());
        Ok(Some(frame))
    }
}

impl Decoder for TgvDecoder {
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
                if let Some(frame) = self.decode_inner(pkt.data())? {
                    self.queue.push_back(frame);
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
        self.last_frame = None;
        self.frame_buffer.clear();
        self.palette = [0; AVPALETTE_COUNT];
        self.flushed = false;
    }

    fn codec_id(&self) -> i32 {
        AV_CODEC_ID_TGV
    }

    fn name(&self) -> &'static str {
        "eatgv"
    }
}
